import os

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")


@pytest.fixture(autouse=True)
def isolated_settings(tmp_path, monkeypatch):
    """Never read or write the user's saved settings (ui/persist.py) from a test."""
    path = tmp_path / "settings.ini"
    monkeypatch.setenv("PLUTO_COM_SETTINGS", str(path))
    return path


@pytest.fixture(scope="session")
def qt_app():
    """One QApplication for the whole run: a QGuiApplication made by one test file would
    crash the widget tests of another."""
    QtWidgets = pytest.importorskip("PySide6.QtWidgets")
    return QtWidgets.QApplication.instance() or QtWidgets.QApplication([])


def dispose_window(win) -> None:
    """Close a MainWindow and delete it now, while its Python objects are still alive.

    A bare deleteLater() runs at some later event-loop pass (or at exit), after Python may
    have dropped pyqtgraph's wrappers: their overrides then run on half-deleted items and
    crash the process."""
    from PySide6.QtCore import QCoreApplication, QEvent
    win.hide()
    win.disconnect_device()
    win.deleteLater()
    QCoreApplication.sendPostedEvents(None, QEvent.DeferredDelete)
    QCoreApplication.processEvents()


@pytest.fixture
def sim_window(qt_app, monkeypatch, tmp_path):
    from pluto_com_lite.ui import main_window as mw
    monkeypatch.setattr(mw, "scan_devices", lambda: [])
    win = mw.MainWindow(initial_uri="sim:")
    win._auto_connect("sim:")
    for tab in (win.rx_tab, win.spectrum_tab):
        tab.out_dir.edit.setText(str(tmp_path))
    yield win
    dispose_window(win)
