import os

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")


@pytest.fixture(scope="session")
def qt_app():
    """One QApplication for the whole run: a QGuiApplication made by one test file would
    crash the widget tests of another."""
    QtWidgets = pytest.importorskip("PySide6.QtWidgets")
    return QtWidgets.QApplication.instance() or QtWidgets.QApplication([])


@pytest.fixture
def sim_window(qt_app, monkeypatch, tmp_path):
    from pluto_com_lite.ui import main_window as mw
    monkeypatch.setattr(mw, "scan_devices", lambda: [])
    win = mw.MainWindow(initial_uri="sim:")
    win._auto_connect("sim:")
    for tab in (win.rx_tab, win.spectrum_tab):
        tab.out_dir.edit.setText(str(tmp_path))
    yield win
    win.disconnect_device()
    win.deleteLater()
