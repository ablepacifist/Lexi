"""Controls every light from this machine, each through the backend for its brand."""
from __future__ import annotations

import concurrent.futures
from typing import Any

from .backends import TapoBackend
from .model import LightCommand, LightInventory
from .tuya import TuyaBackend


class DirectBackend:
    def __init__(self, inventory: LightInventory, tapo: TapoBackend, tuya: TuyaBackend):
        self._tapo = tapo
        self._tuya = tuya
        self._tuya_ids = {light.id for light in inventory if light.tuya_id}

    def execute(self, light_ids: list[str], cmd: LightCommand) -> dict[str, str | None]:
        return self._on_both("execute", light_ids, cmd)

    def state(self, light_ids: list[str]) -> dict[str, dict]:
        return self._on_both("state", light_ids)

    def show_frame(self, light_id: str, cmd: LightCommand) -> str | None:
        return self._for(light_id).show_frame(light_id, cmd)

    def identify(self, light_id: str) -> str | None:
        return self._for(light_id).identify(light_id)

    def discover(self) -> list[dict]:
        """Tapo bulbs only: a Tuya light can't be used before it was paired and has a key."""
        return self._tapo.discover()

    def close(self) -> None:
        self._tapo.close()
        self._tuya.close()

    def _for(self, light_id: str) -> TapoBackend | TuyaBackend:
        return self._tuya if light_id in self._tuya_ids else self._tapo

    def _on_both(self, action: str, light_ids: list[str], *arguments: Any) -> dict[str, Any]:
        """Both brands at once, so a slow bulb of one doesn't hold up the other."""
        ids_by_backend: dict[Any, list[str]] = {}
        for light_id in light_ids:
            ids_by_backend.setdefault(self._for(light_id), []).append(light_id)
        with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
            answers = [pool.submit(getattr(backend, action), ids, *arguments)
                       for backend, ids in ids_by_backend.items()]
            return {light_id: value for answer in answers for light_id, value in answer.result().items()}


def build_direct_backend(lights_config: Any, inventory: LightInventory) -> TapoBackend | DirectBackend:
    tapo = TapoBackend(inventory, lights_config.tapo_username, lights_config.tapo_password,
                       host_cache=lights_config.host_cache or None)
    if not any(light.tuya_id for light in inventory):
        return tapo
    return DirectBackend(inventory, tapo, TuyaBackend(inventory, lights_config.tuya_keys))
