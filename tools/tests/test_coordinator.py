import asyncio
from types import SimpleNamespace

import pytest

from conftest import restore_stubs

# Mock homeassistant.helpers.update_coordinator
# The coordinator stub comes from conftest. This module used to install a
# narrower one of its own, and because pytest imports every test module during
# collection it was still active while *other* modules were imported -- so a
# constructor argument missing here broke them, and teardown_module ran far too
# late to help.

# aiohttp_client comes from conftest too, which defines a real ModuleType with
# `async_get_clientsession`. This module used to install a bare MagicMock over it
# -- the same mistake the note above describes, and with the same reach: it was
# live while every later module was imported, so anything binding
# `async_get_clientsession` during collection got the mock instead. It was never
# even referenced here.

# homeassistant.helpers.dispatcher comes from conftest; installing another stub
# here would clobber it for every module collected afterwards.

from custom_components.ha_creality_ws.coordinator import KCoordinator


class HassStub:
    def __init__(self, loop=None):
        if loop is None:
            loop = asyncio.get_running_loop()
        self.loop = loop
        self.states = SimpleNamespace(get=self._get_state)
        self._state_map = {}

    def set_state(self, entity_id: str, state: str):
        self._state_map[entity_id] = SimpleNamespace(state=state)

    def _get_state(self, entity_id: str):
        return self._state_map.get(entity_id)


def test_wait_for_fields_success():
    async def run():
        hass = HassStub()
        coord = KCoordinator(hass, host="dummy")
        # simulate incoming telemetry
        coord.data = {"model": "K1C"}
        assert await coord.wait_for_fields(["model"], timeout=0.2) is True
        # missing field scenario
        assert await coord.wait_for_fields(["nonexistent"], timeout=0.3) is False

    asyncio.run(run())


PRINTING = {
    "printFileName": "demo.gcode",
    "printProgress": 10,
    "state": 1,
    "deviceState": 0,
}


def _coord_with_send(monkeypatch, hass=None):
    coord = KCoordinator(hass or HassStub(), host="dummy")
    coord._paused_flag = False
    sent: list[dict] = []

    async def fake_send_set_retry(**params):  # noqa: ANN001
        sent.append(params)

    monkeypatch.setattr(coord.client, "send_set_retry", fake_send_set_retry)
    return coord, sent


def test_pause_resume_queue_logic(monkeypatch):
    async def run():
        coord, sent = _coord_with_send(monkeypatch)
        # A genuine printing frame: `state: 1` is what makes it printing. The
        # old version of this test omitted it and still expected an immediate
        # pause, because the coordinator used to treat "has a file name and a
        # progress value" as printing.
        coord.data = dict(PRINTING)

        await coord.request_pause()
        assert sent and sent[-1] == {"pause": 1}

        coord.mark_paused(True)
        await coord.request_resume()
        assert sent and sent[-1] == {"pause": 0}

    asyncio.run(run())


def test_a_pause_queued_for_homing_waits_until_homing_is_over(monkeypatch):
    """R28. request_pause queues while the printer homes, because a pause sent
    mid-move is ignored; the flush then sent it on the very next frame, still
    homing, and cleared the queue as if it had landed."""
    async def run():
        coord, sent = _coord_with_send(monkeypatch)
        coord.data = dict(PRINTING, deviceState=7)
        await coord.request_pause()
        assert sent == [] and coord.pending_pause() is True

        await coord._flush_pending()  # next frame, still homing
        assert sent == []
        assert coord.pending_pause() is True

        coord.data["deviceState"] = 0
        await coord._flush_pending()
        assert sent == [{"pause": 1}]
        assert coord.pending_pause() is False

    asyncio.run(run())


def test_pause_is_not_sent_to_a_finished_print(monkeypatch):
    """The printer has stopped; there is nothing to pause.

    This used to fire `pause=1` at a printer that had already finished, because
    a job at 100% still counted as printing.
    """
    async def run():
        coord, sent = _coord_with_send(monkeypatch)
        coord.data = dict(PRINTING, printProgress=100)
        await coord.request_pause()
        assert sent == []
        assert coord.pending_pause() is False, "and it must not linger for the next print"

    asyncio.run(run())


def test_pause_is_not_sent_to_a_stopped_print(monkeypatch):
    async def run():
        coord, sent = _coord_with_send(monkeypatch)
        coord.data = dict(PRINTING, state=4)
        await coord.request_pause()
        assert sent == []
        assert coord.pending_pause() is False

    asyncio.run(run())


def test_pause_is_queued_while_the_printer_is_still_warming_up(monkeypatch):
    """A job starting runs its self-test before it prints (state 1 with
    withSelfTest 1-99 on the K1C start capture): busy, not yet printing, so the
    pause waits for the print itself."""
    async def run():
        coord, sent = _coord_with_send(monkeypatch)
        coord.data = dict(PRINTING, printProgress=0, withSelfTest=1)
        await coord.request_pause()
        assert sent == []
        assert coord.pending_pause() is True

        # ...and lands on the frame that starts printing.
        coord.data = dict(PRINTING, withSelfTest=100)
        await coord._flush_pending()
        assert sent == [{"pause": 1}]
        assert coord.pending_pause() is False

    asyncio.run(run())


# What a printer reports for as long as it sits idle after a job: state 0 with
# the last file still named and the progress reset to 0 (R10's telemetry, and
# a cancelled job ends the same way). It derives as "processing".
IDLE_AFTER_A_JOB = {
    "printFileName": "/x/a.gcode",
    "printProgress": 0,
    "state": 0,
    "deviceState": 0,
}


@pytest.mark.parametrize("press", ["request_pause", "request_resume"])
def test_a_press_on_a_printer_idle_after_its_job_does_not_fire_on_the_next(monkeypatch, press):
    """"processing" counted as a job about to start, so a press on an idle
    printer that merely kept its last file name was queued, survived every idle
    frame, and paused (or resumed) the next print on its first frame."""
    async def run():
        coord, sent = _coord_with_send(monkeypatch)
        coord.data = dict(IDLE_AFTER_A_JOB)
        await getattr(coord, press)()
        for _ in range(3):  # the printer idles on
            await coord._flush_pending()
        assert coord.pending_pause() is False
        assert coord.pending_resume() is False

        # The next print starts.
        coord.data = {"printFileName": "/x/b.gcode", "printProgress": 1, "state": 1, "deviceState": 1}
        await coord._flush_pending()
        assert sent == []

    asyncio.run(run())


def test_a_pause_queued_in_a_job_that_then_idles_is_dropped(monkeypatch):
    """A job ended by a cancel that leaves state 0 behind (rather than 4) sits
    in "processing" too. Once the end is confirmed the queue goes with it."""
    async def run():
        coord, sent = _coord_with_send(monkeypatch)
        watch = coord._job_end_watch
        coord.data = dict(PRINTING, deviceState=7)  # homing: queued
        watch.observe(state="printing", progress=10, filename="demo.gcode", now_mono=0.0)
        await coord.request_pause()
        assert coord.pending_pause() is True

        # A state-0 stretch inside the job is not its end: the pause waits.
        coord.data = dict(PRINTING, state=0)
        watch.observe(state="processing", progress=10, filename="demo.gcode", now_mono=1.0)
        await coord._flush_pending()
        assert coord.pending_pause() is True

        # It persists until the watch calls the job over.
        watch.observe(state="processing", progress=10, filename="demo.gcode", now_mono=60.0)
        assert watch.ended is True
        await coord._flush_pending()
        assert coord.pending_pause() is False

        coord.data = {"printFileName": "demo.gcode", "printProgress": 1, "state": 1, "deviceState": 1}
        await coord._flush_pending()
        assert sent == []

    asyncio.run(run())


class _ClockLoop:
    """A loop whose time() the test sets; enough for the coordinator here."""

    def __init__(self):
        self.now = 1000.0

    def time(self):
        return self.now


def test_a_pause_queued_in_self_test_survives_a_processing_frame_and_lands_on_printing(monkeypatch):
    """The end watch never arms on self-test, so the queue was dropped on the
    first state-0/7/9 frame between the self-test and printing: the pause
    pressed while the printer warmed up was lost and the print ran on."""
    async def run():
        coord, sent = _coord_with_send(monkeypatch)
        coord.data = dict(PRINTING, printProgress=0, withSelfTest=1)
        await coord.request_pause()
        assert coord.pending_pause() is True

        coord.data = dict(PRINTING, printProgress=0, withSelfTest=100, state=0)
        await coord._flush_pending()
        assert coord.pending_pause() is True
        assert sent == []

        coord.data = dict(PRINTING, printProgress=0, withSelfTest=100)
        await coord._flush_pending()
        assert sent == [{"pause": 1}]
        assert coord.pending_pause() is False

    asyncio.run(run())


def test_a_pause_pressed_while_the_k1c_is_starting_a_job_is_queued(monkeypatch):
    """State 9 is the K1C starting a job (R89; k1c_print_start.jsonl and
    k1c_cancel_during_self_test.jsonl both show it before state 1). It is never
    what an idle printer reports, so a press there waits for the print."""
    async def run():
        coord, sent = _coord_with_send(monkeypatch)
        coord.data = dict(PRINTING, printProgress=0, state=9)
        await coord.request_pause()
        assert coord.pending_pause() is True
        assert sent == []

        coord.data = dict(PRINTING, printProgress=0)
        await coord._flush_pending()
        assert sent == [{"pause": 1}]

    asyncio.run(run())


def test_a_pause_queued_before_a_job_that_then_idles_unseen_is_dropped(monkeypatch):
    """A queue kept through "processing" for a job the end watch never saw
    running cannot wait for the watch to call it over: it is dropped once the
    printer has sat there as long as the watch takes to confirm an end."""
    async def run():
        hass = HassStub(loop=_ClockLoop())
        coord, sent = _coord_with_send(monkeypatch, hass=hass)
        monkeypatch.setattr(type(coord), "available", property(lambda self: True))
        coord.data = dict(PRINTING, printProgress=0, withSelfTest=1)
        await coord.request_pause()

        coord.data = dict(IDLE_AFTER_A_JOB, printFileName="demo.gcode")
        await coord._flush_pending()
        hass.loop.now += 5
        await coord._flush_pending()
        assert coord.pending_pause() is True
        hass.loop.now += 60
        await coord._flush_pending()
        assert coord.pending_pause() is False

        coord.data = dict(PRINTING, printProgress=1)
        await coord._flush_pending()
        assert sent == []

    asyncio.run(run())


def test_a_queued_action_is_dropped_when_the_job_ends(monkeypatch):
    """Otherwise it stays armed and pauses the *next* print as it starts."""
    async def run():
        coord, sent = _coord_with_send(monkeypatch)
        coord.data = dict(PRINTING, deviceState=7)
        await coord.request_pause()
        assert coord.pending_pause() is True

        coord.data = dict(PRINTING, printProgress=100)
        await coord._flush_pending()
        assert coord.pending_pause() is False
        assert sent == []

        # A brand new print must start unpaused.
        coord.data = {"printFileName": "next.gcode", "printProgress": 1, "state": 1}
        await coord._flush_pending()
        assert sent == []

    asyncio.run(run())


def test_pausing_an_already_paused_print_does_nothing(monkeypatch):
    async def run():
        coord, sent = _coord_with_send(monkeypatch)
        coord.data = dict(PRINTING, state=5)
        coord.mark_paused(True)
        await coord.request_pause()
        assert sent == []
        assert coord.pending_pause() is False

    asyncio.run(run())


def test_resume_is_not_queued_for_an_idle_printer(monkeypatch):
    async def run():
        coord, sent = _coord_with_send(monkeypatch)
        coord.data = {}
        await coord.request_resume()
        assert sent == []
        assert coord.pending_resume() is False

    asyncio.run(run())


def test_a_stale_error_code_does_not_block_pausing(monkeypatch):
    """derive_print_state calls any non-zero errcode "error"; a code the printer
    never clears must not make the printer unpausable for the rest of the job."""
    async def run():
        coord, sent = _coord_with_send(monkeypatch)
        coord.data = dict(PRINTING, err={"errcode": 521, "key": 1})
        await coord.request_pause()
        # The job is still printing underneath the stale code, so the pause goes
        # straight out rather than being queued or discarded.
        assert sent == [{"pause": 1}]

    asyncio.run(run())


def test_power_switch_logic():
    # we can create a loop for hass stub explicitly for consistency
    loop = asyncio.new_event_loop()
    try:
        hass = HassStub(loop=loop)
        coord = KCoordinator(hass, host="dummy", power_switch="switch.printer")
        # Switch not set yet -> power_is_off True (fail-safe)
        assert coord.power_is_off() is True
        hass.set_state("switch.printer", "off")
        assert coord.power_is_off() is True
        hass.set_state("switch.printer", "on")
        assert coord.power_is_off() is False
        hass.set_state("switch.printer", "unavailable")
        assert coord.power_is_off() is True
    finally:
        loop.close()


def teardown_module(_module):
    restore_stubs(__name__)


# --------------------------------------------------------------------------- #
# R41
# --------------------------------------------------------------------------- #


def test_a_refresh_request_returns_the_pushed_telemetry():
    """`homeassistant.update_entity` on any entity failed with
    NotImplementedError: there was no update method to call."""
    async def run():
        coord = KCoordinator(HassStub(), host="dummy")
        coord.data = {"nozzleTemp": 210}
        assert await coord._async_update_data() == {"nozzleTemp": 210}

    asyncio.run(run())


def test_the_k2_base_is_recognised_when_its_board_code_comes_later():
    """A frame with only `model` latched "not a K2 Base" for good, so the
    chamber target was never read from Moonraker."""
    async def run():
        coord = KCoordinator(HassStub(), host="dummy")
        coord._detect_k2_base({"model": "K2"})
        coord.data = {"model": "K2"}
        assert coord._is_k2_base is None
        coord._detect_k2_base({"modelVersion": "printer hw ver:F021;printer sw ver:1.1.0;"})
        assert coord._is_k2_base is True

    asyncio.run(run())


def test_another_printer_is_settled_once_both_fields_are_known():
    async def run():
        coord = KCoordinator(HassStub(), host="dummy")
        coord._detect_k2_base({"model": "K1C"})
        coord.data = {"model": "K1C"}
        coord._detect_k2_base({"modelVersion": "DWIN sw ver:1.3.5.22;"})
        assert coord._is_k2_base is False

    asyncio.run(run())


def test_the_moonraker_query_names_the_chamber_fan_as_moonraker_reads_it():
    """Moonraker's `_object_parser` makes every GET query key an object name.
    `objects=temperature_fan%20chamber_fan` asked for an object called
    "objects", so the K2 Base chamber target never arrived (R41)."""
    from urllib.parse import parse_qsl

    from custom_components.ha_creality_ws.const import MR_QUERY_PARAMS

    excluded = {"_", "token", "access_token", "connection_id"}
    objects = {k: v for k, v in parse_qsl(MR_QUERY_PARAMS, keep_blank_values=True) if k not in excluded}
    assert "temperature_fan chamber_fan" in objects
    assert "objects" not in objects
    assert "target" in objects["temperature_fan chamber_fan"].split(",")
