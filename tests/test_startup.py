"""Start-up: the requested device, else the first Pluto found, else simulator mode."""

import pytest
from conftest import dispose_window

pytest.importorskip("PySide6.QtWidgets")

from pluto_com_lite import device  # noqa: E402
from pluto_com_lite.ui import main_window as mw  # noqa: E402


class FakePluto(device.SimulatedRadio):
    def info(self):
        return {**super().info(), "Model": "Fake Pluto"}


def _fake_open(uri):
    if device.is_sim_uri(uri):
        return device.SimulatedRadio()
    if uri == "usb:1.2.3":
        return FakePluto()
    raise device.DeviceError(f"Could not open Pluto at '{uri}': No device found")


@pytest.mark.parametrize("found, initial, expect_sim, expect_model", [
    ([], None, True, "Simulator (no hardware)"),                       # nothing attached
    ([("usb:1.2.3", "PlutoSDR")], None, False, "Fake Pluto"),          # first Pluto found
    ([("usb:1.2.3", "PlutoSDR")], "sim:", True, "Simulator (no hardware)"),   # --sim
    ([], "ip:192.0.2.1", True, "Simulator (no hardware)"),            # --uri that fails
])
def test_start_up_falls_back_to_simulator(qt_app, monkeypatch, found, initial, expect_sim,
                                          expect_model):
    monkeypatch.setattr(mw, "scan_devices", lambda: found)
    monkeypatch.setattr(mw, "open_radio", _fake_open)
    monkeypatch.setattr(mw.QMessageBox, "critical",
                        lambda *a, **k: pytest.fail("start-up must not show an error dialog"))
    win = mw.MainWindow(initial_uri=initial)
    try:
        win._auto_connect(initial)
        assert win.radio is not None
        assert win.sim_mode is expect_sim
        assert win.radio.info()["Model"] == expect_model
        assert ("[SIMULATOR]" in win.windowTitle()) is expect_sim
    finally:
        dispose_window(win)
