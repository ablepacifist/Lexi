"""Tuya lights (Monster and the many other brands built on Tuya), controlled over the LAN.

Pairing a light in Tuya's Smart Life app gives it a device id and a secret local key.
With those two the light is controlled from here and no cloud is involved any more.
Pairing it again gives it a new key.

This speaks the numbering that Tuya's color lights have used since 2020: 20 power, 21 mode,
22 brightness, 23 warmth, 24 color. A light that doesn't report number 20 is refused.
"""
from __future__ import annotations

import concurrent.futures
import logging
import threading
import time
from dataclasses import dataclass, field
from typing import Any, Callable

from .model import Light, LightCommand, LightError, LightInventory

logger = logging.getLogger(__name__)

POWER, MODE, BRIGHTNESS, WARMTH, COLOR = "20", "21", "22", "23", "24"
WHITE_MODE, COLOR_MODE = "white", "colour"
WARMEST_KELVIN, COOLEST_KELVIN = 2700, 6500
ONLY_WHITE_KELVIN = 4000        # what a light without a warmth setting reports as its white

SEARCH_SECONDS = 8              # lights announce themselves about every 5 seconds
SEARCH_PAUSE_SECONDS = 30.0     # a light that wasn't there is not searched for again this soon
ANSWER_SECONDS = 3.0
CONFIRM_SECONDS = 1.5           # their Wi-Fi can take half a second; giving up drops the connection
IDLE_STREAM_SECONDS = 10.0      # lights hang up by themselves when nothing is said for a while


class NoAnswer(Exception):
    """The connection failed, so looking for the light again may help."""


@dataclass
class _Stream:
    """The connection that stays open while a light moves by itself."""
    device: Any
    shown: dict[str, Any] = field(default_factory=dict)
    used_at: float = 0.0


def color_code(hue: int, saturation: int, brightness: int) -> str:
    return f"{hue % 360:04x}{saturation * 10:04x}{brightness * 10:04x}"


def read_color_code(code: str) -> tuple[int, int, int]:
    """Hue 0..360, saturation 0..100 and brightness 1..100."""
    hue, saturation, brightness = (int(code[i:i + 4], 16) for i in (0, 4, 8))
    return hue, round(saturation / 10), max(1, round(brightness / 10))


def _brightness_of(now: dict[str, Any]) -> int:
    if now.get(MODE) == COLOR_MODE and now.get(COLOR):
        return read_color_code(now[COLOR])[2]
    return max(1, round(now.get(BRIGHTNESS, 1000) / 10))


def values_for(now: dict[str, Any], command: LightCommand) -> dict[str, Any]:
    """What to set on a light that reports ``now`` so that it does what ``command`` asks."""
    if command.toggle:
        return {POWER: not now[POWER]}
    if command.power is False:
        return {POWER: False}
    values: dict[str, Any] = {POWER: True}
    brightness = command.brightness
    if command.brightness_delta is not None:
        brightness = max(1, min(100, _brightness_of(now) + command.brightness_delta))
    wants_white = command.color_temp is not None or (command.hue is not None and command.saturation == 0)
    if wants_white:  # the white light is much brighter than white mixed from colors
        values[MODE] = WHITE_MODE
        values[BRIGHTNESS] = (brightness or _brightness_of(now)) * 10
        if command.color_temp is not None and WARMTH in now:
            coolness = (command.color_temp - WARMEST_KELVIN) / (COOLEST_KELVIN - WARMEST_KELVIN)
            values[WARMTH] = round(1000 * max(0.0, min(1.0, coolness)))
    elif command.hue is not None:
        if COLOR not in now:
            raise LightError("can't change color")
        saturation = 100 if command.saturation is None else command.saturation
        values[MODE] = COLOR_MODE
        values[COLOR] = color_code(command.hue, saturation, brightness or _brightness_of(now))
    elif brightness is not None:
        if now.get(MODE) == COLOR_MODE and now.get(COLOR):
            hue, saturation, _ = read_color_code(now[COLOR])
            values[COLOR] = color_code(hue, saturation, brightness)
        else:
            values[MODE] = WHITE_MODE
            values[BRIGHTNESS] = brightness * 10
    return values


def state_from(now: dict[str, Any]) -> dict:
    """The same shape ``TapoBackend`` reports: ``color_temp`` is 0 while a color is showing."""
    state: dict = {"reachable": True, "on": bool(now[POWER]), "brightness": _brightness_of(now)}
    shows_color = now.get(MODE) == COLOR_MODE
    if now.get(COLOR):
        state["hs"] = list(read_color_code(now[COLOR])[:2]) if shows_color else [0, 0]
    if shows_color:
        state["color_temp"] = 0
    elif WARMTH in now:
        state["color_temp"] = round(
            WARMEST_KELVIN + now[WARMTH] / 1000 * (COOLEST_KELVIN - WARMEST_KELVIN))
    else:
        state["color_temp"] = ONLY_WHITE_KELVIN
    return state


class TuyaBackend:
    """The same calls as ``TapoBackend``. A command opens a connection, waits until the
    light confirms the change and closes it again, so what it reads is never left over
    from an earlier command. Only lights that move by themselves keep one open."""

    def __init__(self, inventory: LightInventory, keys: dict[str, str], *,
                 tuya_module: Any = None, clock: Callable[[], float] = time.monotonic):
        self._lights = {light.id: light for light in inventory if light.tuya_id}
        self._keys = keys
        self._tuya = tuya_module
        self._clock = clock
        self._found: dict[str, tuple[str, float]] = {}    # light id -> (address, protocol version)
        self._missed_at: dict[str, float] = {}
        self._search_lock = threading.Lock()
        self._locks = {light_id: threading.Lock() for light_id in self._lights}
        self._streams: dict[str, _Stream] = {}

    def execute(self, light_ids: list[str], cmd: LightCommand) -> dict[str, str | None]:
        return self._for_each(light_ids, lambda light_id: self._execute_one(light_id, cmd))

    def state(self, light_ids: list[str]) -> dict[str, dict]:
        return self._for_each(light_ids, self._state_of)

    def show_frame(self, light_id: str, cmd: LightCommand) -> str | None:
        """One small step of a light that moves by itself. It waits a moment until the
        light shows the step, because steps that pile up inside the light come out late."""
        light = self._lights.get(light_id)
        if light is None:
            return "unknown light"
        if cmd.hue is not None:
            saturation = 100 if cmd.saturation is None else cmd.saturation
            look = {MODE: COLOR_MODE, COLOR: color_code(cmd.hue, saturation, cmd.brightness or 100)}
        else:
            look = {MODE: WHITE_MODE, BRIGHTNESS: (cmd.brightness or 100) * 10}
        with self._locks[light_id]:
            try:
                stream = self._open_stream(light)
                step = {number: value for number, value in {POWER: True, **look}.items()
                        if stream.shown.get(number) != value}
                if step:
                    self._send(stream.device, step)
                    stream.shown.update(step)
                    stream.used_at = self._clock()
                return None
            except LightError as exc:
                return str(exc)
            except NoAnswer:
                self._close_stream(light_id)
                return "unreachable"

    def identify(self, light_id: str) -> str | None:
        """Blink one light so you can see which physical light an id is."""
        was_on = self.state([light_id])[light_id].get("on", False)
        for power in (False, True) * 3 + (() if was_on else (False,)):
            error = self.execute([light_id], LightCommand(power=power))[light_id]
            if error:
                return error
            time.sleep(0.6)
        return None

    def close(self) -> None:
        for light_id in list(self._streams):
            with self._locks[light_id]:
                self._close_stream(light_id)

    # -- one light ------------------------------------------------------------
    @staticmethod
    def _for_each(light_ids: list[str], action: Callable[[str], Any]) -> dict[str, Any]:
        ids = list(light_ids)
        if len(ids) < 2:
            return {light_id: action(light_id) for light_id in ids}
        with concurrent.futures.ThreadPoolExecutor(max_workers=len(ids)) as pool:
            return dict(zip(ids, pool.map(action, ids)))

    def _execute_one(self, light_id: str, cmd: LightCommand) -> str | None:
        light = self._lights.get(light_id)
        if light is None:
            return "unknown light"

        def change(device: Any) -> None:
            now = self._read(device)
            values = {number: value for number, value in values_for(now, cmd).items()
                      if now.get(number) != value}
            if not values:
                return
            if self._send(device, values):
                now = self._read(device)
                if all(now.get(number) != value for number, value in values.items()):
                    raise NoAnswer("the light did not make the change")

        with self._locks[light_id]:
            self._close_stream(light_id)
            try:
                self._with_connection(light, change)
                return None
            except LightError as exc:
                return str(exc)
            except NoAnswer:
                return "unreachable"

    def _state_of(self, light_id: str) -> dict:
        light = self._lights.get(light_id)
        if light is None:
            return {"reachable": False}
        with self._locks[light_id]:
            stream = self._streams.get(light_id)
            if stream is not None and self._is_idle(stream):
                self._close_stream(light_id)
            try:
                return state_from(self._with_connection(light, self._read))
            except (LightError, NoAnswer) as exc:
                logger.debug("state of %s failed: %s", light_id, exc)
                return {"reachable": False}

    # -- connections ----------------------------------------------------------
    def _with_connection(self, light: Light, action: Callable[[Any], Any]) -> Any:
        """Run ``action``; when the light doesn't answer, look for it again and retry once."""
        for last_attempt in (False, True):
            device = self._connect(light)
            try:
                return action(device)
            except NoAnswer as exc:
                self._found.pop(light.id, None)
                if last_attempt:
                    raise
                logger.info("light %s failed (%s); retrying once", light.id, exc)
            finally:
                device.close()

    def _connect(self, light: Light) -> Any:
        key = self._keys.get(light.id.replace("-", "_"))
        if not key:
            raise LightError("its Tuya key isn't set")
        address, version = self._find(light)
        device = self._library().Device(light.tuya_id, address, key, version=version,
                                        persist=True, connection_timeout=ANSWER_SECONDS)
        device.set_socketRetryLimit(1)
        device.set_sendRetryLimit(0)
        return device

    def _open_stream(self, light: Light) -> _Stream:
        stream = self._streams.get(light.id)
        if stream is not None and self._is_idle(stream):
            self._close_stream(light.id)
            stream = None
        if stream is None:
            stream = self._streams[light.id] = _Stream(self._connect(light), used_at=self._clock())
            stream.shown = self._read(stream.device)  # a light only confirms what really changes
        return stream

    def _is_idle(self, stream: _Stream) -> bool:
        return self._clock() - stream.used_at > IDLE_STREAM_SECONDS

    def _close_stream(self, light_id: str) -> None:
        stream = self._streams.pop(light_id, None)
        if stream is not None:
            stream.device.close()

    def _library(self) -> Any:
        if self._tuya is None:
            try:
                import tinytuya  # noqa: PLC0415
                import tinytuya.scanner  # noqa: F401, PLC0415
            except ImportError as exc:
                raise LightError("tinytuya isn't installed") from exc
            self._tuya = tinytuya
        return self._tuya

    def _find(self, light: Light) -> tuple[str, float]:
        """Its address and protocol version, from the announcements Tuya lights send."""
        with self._search_lock:  # one search finds every light, so they never each start one
            recently_missed = (self._clock() - self._missed_at.get(light.id, float("-inf"))
                               < SEARCH_PAUSE_SECONDS)
            if light.id not in self._found and not recently_missed:
                wanted = {other.tuya_id: other.id for other in self._lights.values()
                          if other.id not in self._found}
                answers = self._library().scanner.devices(
                    verbose=False, scantime=SEARCH_SECONDS, poll=False, byID=True,
                    wantids=tuple(wanted))
                for tuya_id, light_id in wanted.items():
                    answer = answers.get(tuya_id)
                    if answer and answer.get("ip") and answer.get("version"):
                        self._found[light_id] = (answer["ip"], float(answer["version"]))
                        self._missed_at.pop(light_id, None)
                    else:
                        self._missed_at[light_id] = self._clock()
            if light.id not in self._found:
                raise LightError("not found on the network")
            return self._found[light.id]

    # -- messages -------------------------------------------------------------
    @staticmethod
    def _numbers_in(answer: Any) -> dict[str, Any]:
        if not answer:
            return {}
        if answer.get("Err") == "914":
            raise LightError("its Tuya key doesn't fit (it changes when the light is paired again)")
        if "Error" in answer:
            raise NoAnswer(answer["Error"])
        return answer.get("dps") or {}

    def _read(self, device: Any) -> dict[str, Any]:
        """Everything the light reports. An answer can also be news about one number only."""
        now: dict[str, Any] = {}
        for _ in range(3):
            now.update(self._numbers_in(device.status()))
            if POWER in now and MODE in now:
                return now
        if now:
            raise LightError("isn't supported yet")
        raise NoAnswer("no state received")

    def _send(self, device: Any, values: dict[str, Any]) -> dict[str, Any]:
        """Set ``values`` and return the ones the light didn't confirm in time."""
        self._numbers_in(device.set_multiple_values(values, nowait=True))
        unconfirmed = dict(values)
        deadline = self._clock() + CONFIRM_SECONDS
        device.set_socketTimeout(CONFIRM_SECONDS)
        while unconfirmed and self._clock() < deadline:
            for number, value in self._numbers_in(device.receive()).items():
                if unconfirmed.get(number) == value:
                    del unconfirmed[number]
        device.set_socketTimeout(ANSWER_SECONDS)
        return unconfirmed
