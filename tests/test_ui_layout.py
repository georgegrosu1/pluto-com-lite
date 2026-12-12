"""Layout and usability of the main window (simulator mode)."""

import pytest


def _visible_in_window(win, w) -> bool:
    """True if widget w is shown and lies fully inside the window's area."""
    if not w.isVisible():
        return False
    top_left = w.mapTo(win, w.rect().topLeft())
    bottom_right = w.mapTo(win, w.rect().bottomRight())
    return win.rect().contains(top_left) and win.rect().contains(bottom_right)


@pytest.mark.parametrize("tab_name, buttons", [
    ("tx_tab", ("start_btn", "stop_btn")),
    ("rx_tab", ("start_btn", "stop_btn", "rec_btn")),
    ("spectrum_tab", ("run_btn", "single_btn", "stop_btn", "rec_btn")),
])
def test_action_buttons_are_pinned_outside_the_scroll_area(qt_app, sim_window, tab_name, buttons):
    win = sim_window
    win.resize(1200, 600)                       # short window: the settings have to scroll
    win.show()
    tab = getattr(win, tab_name)
    win.tabs.setCurrentWidget(tab)
    qt_app.processEvents()
    from PySide6.QtWidgets import QScrollArea
    scroll = tab.findChild(QScrollArea)
    assert scroll.verticalScrollBar().maximum() > 0, "settings should overflow at this height"
    for name in buttons:
        btn = getattr(tab, name)
        assert not scroll.widget().isAncestorOf(btn), name
        assert _visible_in_window(win, btn), name
    win.hide()
