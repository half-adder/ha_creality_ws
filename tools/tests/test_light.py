"""The chamber light shows the state it was just switched to.

The setters write HA state straight after sending, but the light read lightSw
from telemetry the printer had not echoed yet, so turning it on showed "off"
until the next frame. Like the temperature targets (#132), the light now
assumes the commanded lightSw until the printer reports it.
"""

import asyncio
import enum
import sys
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from conftest import install_stub_module, restore_stubs

# light.py needs homeassistant.components.light, which the shared conftest omits.
if "homeassistant.components.light" not in sys.modules:
    light_mod = MagicMock()

    class _LightEntity:
        pass

    class _ColorMode(str, enum.Enum):
        BRIGHTNESS = "brightness"
        ONOFF = "onoff"

    light_mod.LightEntity = _LightEntity
    light_mod.ColorMode = _ColorMode
    light_mod.ATTR_BRIGHTNESS = "brightness"
    install_stub_module(__name__, "homeassistant.components.light", light_mod)

from custom_components.ha_creality_ws.coordinator import KCoordinator  # noqa: E402
from custom_components.ha_creality_ws.light import _KLight  # noqa: E402


def teardown_module(_module):
    restore_stubs(__name__)


class _Client:
    def __init__(self, echo=None):
        self._host = "10.0.0.5"
        self.sent = []
        # The client's cumulative state; `echo` is the printer reporting a
        # value while the command is still in flight.
        self.state = {"lightSw": 0}
        self.echo = echo or {}

    async def send_set_retry(self, **params):
        self.sent.append(params)
        self.state.update(self.echo)

    def reported(self, key):
        return self.state.get(key)

    def assume(self, values):
        self.state.update(values)


def _light(lightSw, echo=None):
    coord = SimpleNamespace(
        client=_Client(echo),
        data={"lightSw": lightSw},
        config_entry=SimpleNamespace(data={}, options={}),
        available=True,
        power_is_off=lambda: False,
        async_add_listener=lambda *a, **k: (lambda: None),
    )
    coord.client.state["lightSw"] = lightSw
    coord.merge_telemetry = coord.data.update
    coord.assume_commanded = KCoordinator.assume_commanded.__get__(coord)
    light = _KLight(coord, has_brightness_control=True, led_pin="LED")
    written = []
    light.async_write_ha_state = lambda: written.append((light.is_on, light.brightness))
    # The listeners write HA state, as the real coordinator's do.
    coord.async_update_listeners = light.async_write_ha_state
    return light, coord, written


@pytest.mark.parametrize("kwargs", [{"brightness": 64}, {}])
def test_turning_the_light_on_shows_it_on_straight_away(kwargs):
    light, coord, written = _light(0)
    asyncio.run(light.async_turn_on(**kwargs))
    assert coord.client.sent[0] == {"lightSw": 1}
    assert written and written[-1][0] is True
    assert written[-1][1] == kwargs.get("brightness", 255)
    # Into the state frames are built from too, or the next frame reverts it (#132).
    assert coord.client.state["lightSw"] == 1


def test_turning_the_light_off_shows_it_off_straight_away():
    light, coord, written = _light(1)
    asyncio.run(light.async_turn_off())
    assert coord.client.sent == [{"lightSw": 0}]
    assert written and written[-1][0] is False
    assert coord.client.state["lightSw"] == 0


def test_a_light_state_the_printer_reported_during_the_send_is_kept():
    """It may have refused the command; showing ours instead would lie."""
    light, coord, _written = _light(0, echo={"lightSw": 0.0})
    coord.client.state["lightSw"] = None
    asyncio.run(light.async_turn_on())
    assert coord.client.state["lightSw"] == 0.0
    assert coord.data["lightSw"] == 0
