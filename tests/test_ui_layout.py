"""Layout and usability of the main window (simulator mode)."""

import pytest

from conftest import dispose_window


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


def _new_window(monkeypatch):
    from pluto_com_lite.ui import main_window as mw
    monkeypatch.setattr(mw, "scan_devices", lambda: [])
    win = mw.MainWindow(initial_uri="sim:")
    win._auto_connect("sim:")
    return win


def test_settings_are_restored_in_the_next_session(qt_app, monkeypatch, tmp_path, isolated_settings):
    from pluto_com_lite.dsp.fading import ChannelConfig
    from pluto_com_lite.dsp.modem import ModemParams
    payload = tmp_path / "hello.txt"
    payload.write_text("hello")
    win = _new_window(monkeypatch)
    tx, rx, sa = win.tx_tab, win.rx_tab, win.spectrum_tab
    tx.lo.setValue(868.3)
    tx.att.setValue(-30)
    tx.src_file.setChecked(True)
    tx.file_path.setText(str(payload))
    tx.fec.setCurrentText("Golay (24,12)")
    tx.modem.set_params(ModemParams("16QAM", 100e3, rolloff=0.25))
    rx.lo.setValue(868.3)
    rx.gain.setValue(55)
    rx.save_demod.setChecked(True)
    win.output.set(str(tmp_path / "rx_out"))
    sa.preset.setCurrentText("Custom")
    sa.start_f.setValue(860)
    sa.stop_f.setValue(870)
    sa.cmap.setCurrentText("viridis")
    win.channel.set(ChannelConfig(fading="rician", selective=False, k_factor=6, doppler_hz=7))
    win.tabs.setCurrentWidget(win.channel_tab)
    win.save_settings()
    dispose_window(win)
    assert isolated_settings.exists()

    win = _new_window(monkeypatch)
    tx, rx, sa = win.tx_tab, win.rx_tab, win.spectrum_tab
    assert tx.lo.value() == pytest.approx(868.3)
    assert tx.att.value() == pytest.approx(-30)
    assert tx.src_file.isChecked() and tx.file_path.text() == str(payload)
    assert tx.fec.currentText() == "Golay (24,12)"
    p = tx.modem.params()
    assert (p.modulation, p.symbol_rate, p.rolloff) == ("16QAM", 100e3, 0.25)
    assert rx.lo.value() == pytest.approx(868.3) and rx.gain.value() == pytest.approx(55)
    assert rx.save_demod.isChecked()
    assert rx.out_dir.path() == sa.out_dir.path() == str(tmp_path / "rx_out")
    assert (sa.start_f.value(), sa.stop_f.value()) == (860, 870)
    assert sa.cmap.currentText() == "viridis"
    cfg = win.channel.cfg
    assert (cfg.fading, cfg.selective, cfg.k_factor, cfg.doppler_hz) == ("rician", False, 6, 7)
    assert win.radio.channel == cfg                     # applied to the simulator too
    assert win.tabs.currentWidget() is win.channel_tab
    dispose_window(win)


def test_bad_or_stale_settings_fall_back_to_defaults(qt_app, monkeypatch, tmp_path, isolated_settings):
    from pluto_com_lite.ui import persist as P
    win = _new_window(monkeypatch)
    default_lo = win.tx_tab.lo.value()
    win.tx_tab.file_path.setText(str(tmp_path / "gone.png"))   # deleted before the next start
    win.save_settings()
    dispose_window(win)
    qs = P.store()
    qs.setValue("tx/lo", "not a number")
    qs.setValue("tx/modem", "{broken json")
    qs.setValue("channel/config", '{"fading": "rayleigh", "unknown_field": 1}')
    qs.sync()
    win = _new_window(monkeypatch)
    assert win.tx_tab.lo.value() == default_lo
    assert win.tx_tab.file_path.text() == ""
    assert win.channel.cfg.fading == "rayleigh"
    dispose_window(win)

    qs = P.store()
    qs.setValue("version", P.VERSION + 1)               # saved by another layout: ignored
    qs.setValue("tx/att", -5.0)
    qs.sync()
    win = _new_window(monkeypatch)
    assert win.tx_tab.att.value() != -5.0
    dispose_window(win)


def test_reset_settings_flag_clears_the_store(qt_app, isolated_settings):
    from pluto_com_lite.ui import persist as P
    qs = P.store()
    qs.setValue("version", P.VERSION)
    qs.setValue("tx/att", -5.0)
    qs.sync()
    from pluto_com_lite import app
    import pluto_com_lite.ui.main_window as mw
    shown = []
    orig = mw.MainWindow

    class Probe(orig):
        def show(self):                                  # not on screen; keep it to dispose
            shown.append(self)
    mw.MainWindow = Probe
    try:
        qt_app.exec = lambda: 0
        assert app.main(["--sim", "--reset-settings"]) == 0
    finally:
        mw.MainWindow = orig
        del qt_app.exec
    assert len(shown) == 1
    assert shown[0].tx_tab.att.value() != -5.0
    dispose_window(shown[0])
    assert not P.store().contains("tx/att")


def test_checks_box_is_one_line_until_something_is_wrong(qt_app):
    from pluto_com_lite.limits import ERROR, INFO, WARNING, Issue
    from pluto_com_lite.ui.common import IssuesView
    v = IssuesView()
    v.show()
    note = Issue(INFO, "a note <with> markup")
    warn = Issue(WARNING, "a warning", "fs", {"fs": 2e6})
    err = Issue(ERROR, "an error")

    v.set_issues([])
    assert not v.is_expanded() and v.details.isHidden() and v.fix_btn.isHidden()
    assert "consistent" in v.toggle.text()

    v.set_issues([note, note])                   # notes only: stays one line
    assert not v.is_expanded()
    assert v.toggle.text().endswith("2 notes")
    assert "&lt;with&gt;" in v.details.text()

    v.set_issues([warn, note])                   # a problem appears: opens, offers the fix
    assert v.is_expanded() and v.details.isVisible() and v.fix_btn.isVisible()
    assert "1 warning" in v.toggle.text()
    fixes = []
    v.applyFixes.connect(fixes.append)
    v.fix_btn.click()
    assert fixes == [{"fs": 2e6}]

    v.toggle.click()                             # closed by hand: stays closed for the same problem
    v.set_issues([warn, note])
    assert not v.is_expanded()
    v.set_issues([err, warn])                    # still a problem: no re-open on every check
    assert not v.is_expanded()
    v.set_issues([note])                         # all clear
    v.set_issues([err])                          # a new problem: opens again
    assert v.is_expanded() and "1 error" in v.toggle.text()

    v.set_issues([note])                         # all clear: closes by itself
    assert not v.is_expanded()
    v.toggle.click()                             # opened by hand: stays open while all is clear
    v.set_issues([note, note])
    assert v.is_expanded()
    v.hide()
    v.deleteLater()


def test_spectrum_advanced_settings_are_folded_away(qt_app, monkeypatch, sim_window):
    win = sim_window
    win.resize(1300, 900)
    win.show()
    sa = win.spectrum_tab
    win.tabs.setCurrentWidget(sa)
    qt_app.processEvents()
    hidden = (sa.window, sa.averages, sa.usable, sa.dc, sa.cmap, sa.history)
    visible = (sa.start_f, sa.stop_f, sa.nfft, sa.rbw_lbl, sa.gain, sa.run_btn)
    assert not sa.acq_more.isChecked() and not sa.disp_more.isChecked()
    assert not any(w.isVisible() for w in hidden)
    assert all(w.isVisible() for w in visible)

    sa.window.setCurrentText("Flat-top")                # the summary follows the hidden values
    sa.averages.setValue(16)
    sa.dc.setChecked(False)
    sa.cmap.setCurrentText("viridis")
    qt_app.processEvents()
    assert "Flat-top, 16 avg" in sa.acq_more.text() and "DC spike kept" in sa.acq_more.text()
    assert "viridis" in sa.disp_more.text()

    sa.acq_more.click()
    sa.disp_more.click()
    qt_app.processEvents()
    assert all(w.isVisible() for w in hidden)
    assert sa.acq_more.text() == "Advanced"             # no summary while the rows show

    win.save_settings()                                 # open state is remembered
    win2 = _new_window(monkeypatch)
    try:
        assert win2.spectrum_tab.acq_more.isChecked() and win2.spectrum_tab.disp_more.isChecked()
        assert win2.spectrum_tab.window.currentText() == "Flat-top"
    finally:
        dispose_window(win2)
    win.hide()


def test_one_output_folder_for_every_tab(qt_app, monkeypatch, sim_window, tmp_path,
                                         isolated_settings):
    from PySide6.QtTest import QTest
    win = sim_window
    rx, sa = win.rx_tab, win.spectrum_tab
    target = str(tmp_path / "typed")
    rx.out_dir.edit.clear()
    QTest.keyClicks(rx.out_dir.edit, target)            # typed in the Receive tab ...
    assert win.output.path() == target
    assert sa.out_dir.edit.text() == target             # ... shows in the analyzer too
    assert sa.out_dir.path() == target

    win.output.set(str(tmp_path / "picked"))            # e.g. Browse... or the File menu
    assert rx.out_dir.edit.text() == sa.out_dir.edit.text() == str(tmp_path / "picked")

    win.save_settings()
    win2 = _new_window(monkeypatch)
    try:
        assert win2.output.path() == str(tmp_path / "picked")
    finally:
        dispose_window(win2)

    from pluto_com_lite.ui import persist as P           # older saves: one folder per tab
    qs = P.store()
    qs.remove("output/dir")
    qs.setValue("rx/out_dir", str(tmp_path / "old"))
    qs.sync()
    win3 = _new_window(monkeypatch)
    try:
        assert win3.output.path() == str(tmp_path / "old")
    finally:
        dispose_window(win3)


def test_file_menu(qt_app, monkeypatch, sim_window, tmp_path, isolated_settings):
    import time
    from PySide6.QtWidgets import QFileDialog, QMessageBox
    from pluto_com_lite import recording as R
    from test_recording import FS, PARAMS, noisy, waveform
    win = sim_window
    menu = win.menuBar().actions()[0].menu()
    names = [a.text().replace("&", "") for a in menu.actions() if not a.isSeparator()]
    assert names == ["Decode a recording...", "Output folder...", "Open output folder",
                     "Reset settings...", "Quit"]
    assert win.act_decode.shortcut().toString() == "Ctrl+O"
    assert win.act_quit.shortcut().toString() == "Ctrl+Q"
    assert not hasattr(win.rx_tab, "decode_btn")         # moved out of the Save to disk group

    # Output folder...
    monkeypatch.setattr(QFileDialog, "getExistingDirectory",
                        staticmethod(lambda *a, **k: str(tmp_path / "menu_out")))
    next(a for a in menu.actions() if a.text() == "&Output folder...").trigger()
    assert win.rx_tab.out_dir.path() == str(tmp_path / "menu_out")

    # Decode a recording...: opens the Receive tab, decodes, saves the message
    p = PARAMS["QPSK"]
    text = "decoded through the File menu ".encode() * 10
    _, tx = waveform(p, text)
    rec = R.SigMFRecorder(str(tmp_path / "rec"), FS)
    rec.capture(433.92e6)
    rec.write(noisy(tx))
    rec.close()
    rx = win.rx_tab
    rx.modem.set_params(p)
    rx.fs.setValue(FS / 1e6)
    win.tabs.setCurrentWidget(win.tx_tab)
    monkeypatch.setattr(QFileDialog, "getOpenFileName",
                        staticmethod(lambda *a, **k: (rec.data_path, "")))
    states = []
    rx.decoding_changed.connect(states.append)
    win.act_decode.trigger()
    assert win.tabs.currentWidget() is rx
    assert win.act_decode.text() == "&Stop decoding"
    t0 = time.time()
    while rx.is_decoding() and time.time() - t0 < 20:
        qt_app.processEvents()
        time.sleep(0.01)
    qt_app.processEvents()
    assert states == [True, False]
    assert win.act_decode.text() == "&Decode a recording..."
    assert rx.table.rowCount() == 1
    assert (tmp_path / "menu_out" / "messages.txt").read_text(encoding="utf-8").count(
        "decoded through the File menu") == 10

    # Reset settings...: the store is cleared and not written again on close
    win.save_settings()
    assert "[tx]" in isolated_settings.read_text()
    monkeypatch.setattr(QMessageBox, "question", staticmethod(lambda *a, **k: QMessageBox.Yes))
    win.reset_settings()
    win.close()
    from pluto_com_lite.ui import persist as P
    assert P.store().allKeys() == []


def test_receive_tab_follows_the_transmit_tab_in_simulator_mode(qt_app, sim_window):
    from pluto_com_lite.dsp.modem import ModemParams
    win = sim_window
    win.show()
    tx, rx = win.tx_tab, win.rx_tab
    win.tabs.setCurrentWidget(rx)
    assert rx.follow_tx.isChecked() and rx.follow_tx.isVisible() and rx.following_tx()
    assert rx.copy_btn.isHidden()
    assert not rx.lo.isEnabled() and not rx.fs.isEnabled() and not rx.modem.mod.isEnabled()
    assert rx.modem.max_cfo.isEnabled() and rx.modem.thr.isEnabled()    # receiver-only

    rx.modem.max_cfo.setValue(35)
    rx.demod_on.setChecked(False)
    tx.lo.setValue(868.1)
    tx.fs.setValue(2.0)
    tx.modem.set_params(ModemParams("OFDM", 100e3, ofdm_nfft=128, ofdm_used=96))
    qt_app.processEvents()
    assert rx.lo.value() == pytest.approx(868.1) and rx.fs.value() == pytest.approx(2.0)
    p = rx.modem.params()
    assert (p.modulation, p.ofdm_nfft, p.ofdm_used) == ("OFDM", 128, 96)
    assert p.max_cfo == pytest.approx(35e3)             # kept: set on the receiver side
    assert not rx.demod_on.isChecked()                  # following does not touch it

    rx.follow_tx.setChecked(False)                      # by hand again
    assert rx.lo.isEnabled() and rx.modem.mod.isEnabled() and rx.copy_btn.isVisible()
    assert rx.lo.toolTip() == "RX local oscillator frequency"
    tx.lo.setValue(433.5)
    qt_app.processEvents()
    assert rx.lo.value() == pytest.approx(868.1)
    rx.copy_btn.click()                                 # one-off copy still there
    assert rx.lo.value() == pytest.approx(433.5) and rx.demod_on.isChecked()

    rx.follow_tx.setChecked(True)
    win.radio.simulated = False                         # with a Pluto: no following
    rx.on_device_changed(win.radio)
    assert rx.follow_tx.isHidden() and not rx.following_tx()
    assert rx.lo.isEnabled() and rx.copy_btn.isVisible()
    win.radio.simulated = True
    win.hide()


def test_keyboard_shortcuts(qt_app, sim_window):
    import time
    from PySide6.QtCore import Qt
    from PySide6.QtTest import QTest
    win = sim_window
    win.show()
    win.activateWindow()
    tx, rx, sa = win.tx_tab, win.rx_tab, win.spectrum_tab
    keys = {a.text().replace("&", ""): a.shortcut().toString()
            for a in win.menuBar().actions()[1].menu().actions() if not a.isSeparator()}
    assert keys == {"Start / stop": "F5", "Single sweep (Spectrum analyzer)": "F6",
                    "Record raw IQ on / off": "Ctrl+R", "Stop transmitting": "Esc"}
    assert "Shortcut: F5" in tx.start_btn.toolTip() and "Shortcut: Ctrl+R" in rx.rec_btn.toolTip()

    win.tabs.setCurrentWidget(tx)
    qt_app.processEvents()
    QTest.keyClick(win, Qt.Key_F5)                      # a real key press reaches the action
    assert win.radio.tx_active
    win.tabs.setCurrentWidget(rx)
    win.act_start_stop.trigger()                        # F5 in the Receive tab: RX on
    assert rx.is_running() and win.radio.tx_active
    win.act_record.trigger()                            # Ctrl+R: recording
    assert rx.rec_btn.isChecked()
    t0 = time.time()
    while time.time() - t0 < 0.3:                       # record a few buffers
        qt_app.processEvents()
        time.sleep(0.02)
    win.act_record.trigger()
    assert not rx.rec_btn.isChecked()
    win.act_stop_tx.trigger()                           # Esc from the Receive tab: TX off
    assert not win.radio.tx_active and rx.is_running()
    win.act_start_stop.trigger()                        # F5 again: RX off
    t0 = time.time()
    while rx.is_running() and time.time() - t0 < 5:
        qt_app.processEvents()
        time.sleep(0.02)
    assert not rx.is_running()

    win.tabs.setCurrentWidget(win.device_tab)           # no start/stop here: a hint only
    win.act_start_stop.trigger()
    assert "F5" in win.statusBar().currentMessage()
    win.act_single.trigger()                            # F6: one sweep in the analyzer
    assert win.tabs.currentWidget() is sa and sa.is_running()
    t0 = time.time()
    while sa.is_running() and time.time() - t0 < 10:
        qt_app.processEvents()
        time.sleep(0.02)
    assert not sa.is_running()
    win.hide()


def test_tx_start_never_sends_a_stale_waveform(qt_app, sim_window):
    from pluto_com_lite.dsp.modem import ModemParams
    win = sim_window
    tx = win.tx_tab
    tx.modem.set_params(ModemParams("QPSK", 125e3))
    tx.regenerate()
    old = tx.waveform
    tx.modem.set_params(ModemParams("BPSK", 250e3))     # Start pressed within the debounce
    assert tx._regen.isActive()
    tx.start()
    assert win.radio.tx_active
    assert tx.waveform is not old and "BPSK" in tx.waveform.description
    tx.stop()
