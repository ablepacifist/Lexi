"""TuyaBackend against a fake tinytuya. No light and no network, and tinytuya need not be installed."""
import types

import pytest

from lexi.config import load_config
from lexi.lights import build_light_router
from lexi.lights.direct import DirectBackend, build_direct_backend
from lexi.lights.model import LightCommand, LightInventory
from lexi.lights.tuya import (
    BRIGHTNESS, COLOR, IDLE_STREAM_SECONDS, MODE, POWER, SEARCH_PAUSE_SECONDS, WARMTH, TuyaBackend,
    color_code, read_color_code, state_from, values_for)

WHITE = {POWER: True, MODE: "white", BRIGHTNESS: 1000, COLOR: "000003e803e8"}
BLUE = {POWER: True, MODE: "colour", BRIGHTNESS: 1000, COLOR: color_code(240, 100, 50)}


class FakeLight:
    """What is inside the light: its numbers, and the news waiting for each connection."""

    def __init__(self, numbers, version="3.5", ip="192.168.1.20"):
        self.numbers = dict(numbers)
        self.version, self.ip = version, ip
        self.received = []
        self.connections = 0
        self.failures = 0          # this many of the next messages get no connection
        self.deaf = False          # receives, but doesn't change anything
        self.wrong_key = False
        self.partial_reads = 0     # this many status answers are news about one number only


class FakeConnection:
    def __init__(self, light):
        self.light, self.news, self.closed = light, [], False
        light.connections += 1

    def set_socketRetryLimit(self, _): pass
    def set_sendRetryLimit(self, _): pass
    def set_socketTimeout(self, _): pass

    def _problem(self):
        if self.light.wrong_key:
            return {"Error": "Check device key or version", "Err": "914", "Payload": None}
        if self.light.failures:
            self.light.failures -= 1
            return {"Error": "Network Error: Unable to Connect", "Err": "901", "Payload": None}
        return None

    def status(self):
        problem = self._problem()
        if problem:
            return problem
        if self.light.partial_reads:
            self.light.partial_reads -= 1
            return {"dps": {POWER: self.light.numbers[POWER]}}
        return {"dps": dict(self.light.numbers)}

    def set_multiple_values(self, values, nowait=False):
        assert nowait
        problem = self._problem()
        if problem:
            return problem
        self.light.received.append(dict(values))
        self.news.append(None)     # a bare "received" comes first
        if not self.light.deaf:
            for number, value in values.items():
                if self.light.numbers.get(number) != value:
                    self.light.numbers[number] = value
                    self.news.append({"dps": {number: value}})
        return None

    def receive(self):
        return self.news.pop(0) if self.news else None

    def close(self):
        self.closed = True


class FakeTuya:
    def __init__(self, lights):
        self.lights = lights       # tuya id -> FakeLight
        self.searches = []
        self.connections = []
        self.scanner = types.SimpleNamespace(devices=self._devices)

    def _devices(self, *, wantids, **_):
        self.searches.append(wantids)
        return {i: {"ip": self.lights[i].ip, "version": self.lights[i].version}
                for i in wantids if i in self.lights}

    def Device(self, tuya_id, address, key, *, version, persist, connection_timeout):
        assert key == f"key-of-{tuya_id}" and version == float(self.lights[tuya_id].version)
        connection = FakeConnection(self.lights[tuya_id])
        self.connections.append(connection)
        return connection


class Clock:
    def __init__(self):
        self.now = 1000.0

    def __call__(self):
        self.now += 0.01           # so that waiting for an answer ends
        return self.now


def inventory():
    return LightInventory.from_dict({"light": [
        {"id": "lamp", "names": ["lamp"], "mac": "AA:BB:CC:DD:EE:01"},
        {"id": "monster-1", "names": ["monster one"], "tuya_id": "tuya-a"},
        {"id": "monster-2", "names": ["monster two"], "tuya_id": "tuya-b"},
    ]})


@pytest.fixture
def world():
    lights = {"tuya-a": FakeLight(WHITE), "tuya-b": FakeLight(BLUE, version="3.3")}
    tuya, clock = FakeTuya(lights), Clock()
    backend = TuyaBackend(inventory(), {"monster_1": "key-of-tuya-a", "monster_2": "key-of-tuya-b"},
                          tuya_module=tuya, clock=clock)
    return types.SimpleNamespace(backend=backend, tuya=tuya, clock=clock,
                                 one=lights["tuya-a"], two=lights["tuya-b"], lights=lights)


def run(world, light_id="monster-1", **command):
    return world.backend.execute([light_id], LightCommand(**command))[light_id]


# ── the numbers ──────────────────────────────────────────────────────────────

@pytest.mark.parametrize("hue, saturation, brightness", [(0, 100, 100), (240, 1, 1), (359, 55, 33)])
def test_a_color_survives_the_round_trip(hue, saturation, brightness):
    assert read_color_code(color_code(hue, saturation, brightness)) == (hue, saturation, brightness)


def test_hue_360_is_the_same_red_as_0():
    assert color_code(360, 100, 100) == color_code(0, 100, 100) == "000003e803e8"


@pytest.mark.parametrize("now, command, expected", [
    (WHITE, dict(power=False), {POWER: False}),
    (WHITE, dict(toggle=True), {POWER: False}),
    ({**WHITE, POWER: False}, dict(toggle=True), {POWER: True}),
    (WHITE, dict(hue=120, saturation=80, brightness=40),
     {POWER: True, MODE: "colour", COLOR: color_code(120, 80, 40)}),
    (BLUE, dict(hue=120), {POWER: True, MODE: "colour", COLOR: color_code(120, 100, 50)}),
    (WHITE, dict(brightness=30), {POWER: True, MODE: "white", BRIGHTNESS: 300}),
    (BLUE, dict(brightness=30), {POWER: True, COLOR: color_code(240, 100, 30)}),
    (BLUE, dict(brightness_delta=25), {POWER: True, COLOR: color_code(240, 100, 75)}),
    (BLUE, dict(brightness_delta=-80), {POWER: True, COLOR: color_code(240, 100, 1)}),
    (WHITE, dict(brightness_delta=25), {POWER: True, MODE: "white", BRIGHTNESS: 1000}),
    (BLUE, dict(hue=0, saturation=0), {POWER: True, MODE: "white", BRIGHTNESS: 500}),
    (BLUE, dict(color_temp=4000, brightness=80), {POWER: True, MODE: "white", BRIGHTNESS: 800}),
    ({**WHITE, WARMTH: 0}, dict(color_temp=6500),
     {POWER: True, MODE: "white", BRIGHTNESS: 1000, WARMTH: 1000}),
    ({**WHITE, WARMTH: 0}, dict(color_temp=2500),
     {POWER: True, MODE: "white", BRIGHTNESS: 1000, WARMTH: 0}),
])
def test_what_a_command_sets(now, command, expected):
    assert values_for(now, LightCommand(**command)) == expected


@pytest.mark.parametrize("now, expected", [
    (BLUE, {"on": True, "brightness": 50, "hs": [240, 100], "color_temp": 0}),
    (WHITE, {"on": True, "brightness": 100, "hs": [0, 0], "color_temp": 4000}),
    ({**WHITE, WARMTH: 1000, POWER: False}, {"on": False, "brightness": 100, "hs": [0, 0], "color_temp": 6500}),
    ({POWER: True, MODE: "white", BRIGHTNESS: 10}, {"on": True, "brightness": 1, "color_temp": 4000}),
])
def test_the_reported_state(now, expected):
    assert state_from(now) == {"reachable": True, **expected}


# ── commands ─────────────────────────────────────────────────────────────────

def test_a_command_sends_only_what_changes_and_closes_its_connection(world):
    assert run(world, hue=240, saturation=100) is None
    assert world.one.received == [{MODE: "colour", COLOR: color_code(240, 100, 100)}]
    assert all(connection.closed for connection in world.tuya.connections)


def test_nothing_is_sent_when_the_light_already_is_like_that(world):
    assert run(world, power=True) is None
    assert world.one.received == []


def test_one_search_finds_every_light_and_is_remembered(world):
    both = ["monster-1", "monster-2"]
    assert world.backend.execute(both, LightCommand(power=False)) == {"monster-1": None, "monster-2": None}
    world.backend.state(both)
    assert [set(search) for search in world.tuya.searches] == [{"tuya-a", "tuya-b"}]


def test_a_dropped_connection_is_retried_after_looking_for_the_light_again(world):
    run(world, power=False)
    world.one.failures = 1
    assert run(world, power=True) is None
    assert len(world.tuya.searches) == 2 and world.one.numbers[POWER] is True


def test_a_light_that_keeps_failing_is_unreachable(world):
    world.one.failures = 9
    assert run(world, power=False) == "unreachable"
    assert world.backend.state(["monster-1"]) == {"monster-1": {"reachable": False}}


def test_a_light_that_ignores_the_command_is_not_reported_as_done(world):
    world.one.deaf = True
    assert run(world, power=False) == "unreachable"


def test_a_missing_light_is_searched_for_once_in_a_while_not_every_time(world):
    missing = world.lights.pop("tuya-a")
    assert run(world, power=False) == run(world, power=False) == "not found on the network"
    assert len(world.tuya.searches) == 1
    world.lights["tuya-a"] = missing
    world.clock.now += SEARCH_PAUSE_SECONDS
    assert run(world, power=False) is None


def test_a_wrong_or_missing_key_is_reported_as_that(world):
    world.one.wrong_key = True
    assert "key doesn't fit" in run(world, power=False)
    world.backend._keys.clear()
    assert "key isn't set" in run(world, power=False)


def test_news_about_one_number_is_not_taken_for_the_whole_state(world):
    world.one.partial_reads = 2
    assert world.backend.state(["monster-1"])["monster-1"]["brightness"] == 100


def test_a_light_with_other_numbers_is_refused(world):
    world.one.numbers = {"1": True, "2": "white"}
    assert run(world, power=False) == "isn't supported yet"


def test_a_white_light_cannot_show_color(world):
    del world.one.numbers[COLOR]
    assert run(world, hue=10) == "can't change color"


def test_identify_blinks_and_leaves_the_light_as_it_was(world, monkeypatch):
    monkeypatch.setattr("lexi.lights.tuya.time.sleep", lambda _: None)
    world.one.numbers[POWER] = False
    assert world.backend.identify("monster-1") is None
    assert world.one.received == [{POWER: True}, {POWER: False}] * 3


def test_unknown_lights(world):
    assert world.backend.show_frame("lamp", LightCommand(hue=1)) == "unknown light"
    assert world.backend.execute(["lamp"], LightCommand(power=True)) == {"lamp": "unknown light"}
    assert world.backend.state(["lamp"]) == {"lamp": {"reachable": False}}


# ── lights that move by themselves ───────────────────────────────────────────

def frame(world, hue, brightness=100):
    return world.backend.show_frame("monster-1", LightCommand(hue=hue, saturation=100, brightness=brightness))


def test_steps_share_one_connection_and_send_only_the_new_color(world):
    assert [frame(world, hue) for hue in (10, 20, 20, 30)] == [None] * 4
    assert world.one.connections == 1
    assert world.one.received == [{MODE: "colour", COLOR: color_code(10, 100, 100)},
                                  {COLOR: color_code(20, 100, 100)}, {COLOR: color_code(30, 100, 100)}]


def test_a_step_also_turns_the_light_on(world):
    world.one.numbers[POWER] = False
    frame(world, 10)
    assert world.one.numbers[POWER] is True


def test_every_step_is_confirmed_so_none_pile_up(world):
    for hue in range(0, 200, 10):
        frame(world, hue)
    assert world.tuya.connections[0].news == []


def test_a_failed_step_is_reported_and_the_next_one_reconnects(world):
    frame(world, 10)
    world.one.failures = 1
    assert frame(world, 20) == "unreachable"
    assert frame(world, 30) is None and world.one.connections == 2


def test_a_command_ends_the_open_connection(world):
    frame(world, 10)
    run(world, power=False)
    assert all(connection.closed for connection in world.tuya.connections)


def test_reading_the_state_leaves_a_moving_light_alone_but_closes_a_forgotten_connection(world):
    frame(world, 10)
    world.backend.state(["monster-1"])
    assert not world.tuya.connections[0].closed
    world.clock.now += IDLE_STREAM_SECONDS
    world.backend.state(["monster-1"])
    assert world.tuya.connections[0].closed


def test_close_ends_everything(world):
    frame(world, 10)
    world.backend.close()
    assert all(connection.closed for connection in world.tuya.connections)


# ── both brands together ─────────────────────────────────────────────────────

class FakeBackend:
    def __init__(self, name):
        self.name, self.asked, self.closed = name, [], False

    def execute(self, ids, cmd):
        self.asked.append(ids)
        return {i: self.name for i in ids}

    def state(self, ids):
        return {i: {"from": self.name} for i in ids}

    def show_frame(self, light_id, cmd):
        return self.name

    identify = lambda self, light_id: self.name
    discover = lambda self: [self.name]

    def close(self):
        self.closed = True


def test_each_light_goes_to_the_backend_for_its_brand():
    tapo, tuya = FakeBackend("tapo"), FakeBackend("tuya")
    backend = DirectBackend(inventory(), tapo, tuya)
    every_light = ["monster-1", "lamp", "monster-2"]
    assert backend.execute(every_light, LightCommand(power=True)) == {
        "lamp": "tapo", "monster-1": "tuya", "monster-2": "tuya"}
    assert tapo.asked == [["lamp"]] and tuya.asked == [["monster-1", "monster-2"]]
    assert backend.state(["lamp"]) == {"lamp": {"from": "tapo"}}
    assert backend.show_frame("monster-1", None) == backend.identify("monster-2") == "tuya"
    assert backend.show_frame("lamp", None) == "tapo" and backend.discover() == ["tapo"]
    backend.close()
    assert tapo.closed and tuya.closed


def test_only_an_inventory_with_tuya_lights_gets_both(monkeypatch, tmp_path):
    monkeypatch.setattr("lexi.config._MODULE_DIR", tmp_path)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("MASTER_ENV_FILE", str(tmp_path / "none"))
    (tmp_path / ".env").write_text("TUYA_KEY_MONSTER_1='a=b#c:d$e/f(g)h'\n")
    (tmp_path / "lights.toml").write_text('[[light]]\nid = "monster-1"\ntuya_id = "tuya-a"\n')
    config = load_config()
    assert config.lights.tuya_keys == {"monster_1": "a=b#c:d$e/f(g)h"}
    config.lights.file = str(tmp_path / "lights.toml")
    assert isinstance(build_light_router(config, use_mqtt=False)._direct, DirectBackend)
    tapo_only = LightInventory.from_dict({"light": [{"id": "lamp", "mac": "AA:BB:CC:DD:EE:01"}]})
    assert not isinstance(build_direct_backend(config.lights, tapo_only), DirectBackend)
