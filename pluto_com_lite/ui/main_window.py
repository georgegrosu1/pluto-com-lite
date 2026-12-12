"""Main window: device connection, tabs, RX ownership arbitration."""

from __future__ import annotations

from PySide6.QtCore import Qt, QTimer, Signal
from PySide6.QtGui import QAction, QGuiApplication, QKeySequence
from PySide6.QtWidgets import (QComboBox, QLabel, QMainWindow, QMessageBox, QPushButton,
                               QSizePolicy, QTabWidget, QToolBar, QWidget)

from ..device import DeviceError, is_sim_uri, open_radio, scan_devices
from ..limits import HwLimits
from .. import recording as R
from . import persist as P
from .common import OutputFolder
from .channel_panel import ChannelModel
from .channel_tab import ChannelTab
from .device_tab import DeviceTab
from .rx_tab import RxTab
from .spectrum_tab import SpectrumTab
from .tx_tab import TxTab


TITLE = "pluto-com-lite - ADALM-PLUTO transceiver & spectrum analyzer"


class MainWindow(QMainWindow):
    tx_state_changed = Signal()

    def __init__(self, initial_uri: str | None = None):
        super().__init__()
        self.setWindowTitle(TITLE)
        self.resize(1500, 950)
        self.radio = None
        self.sim_mode = False
        self._default_limits = HwLimits(rx_lo_min=70e6, rx_lo_max=6e9, tx_lo_min=70e6,
                                        tx_lo_max=6e9, rx_bw_max=56e6, tx_bw_max=40e6)

        tb = QToolBar("Device")
        tb.setMovable(False)
        self.addToolBar(tb)
        tb.addWidget(QLabel(" Device: "))
        self.uri = QComboBox()
        self.uri.setEditable(True)
        self.uri.setMinimumWidth(420)
        tb.addWidget(self.uri)
        scan = QAction("Scan", self)
        scan.triggered.connect(self.scan)
        tb.addAction(scan)
        self.conn_btn = QPushButton("Connect")
        self.conn_btn.clicked.connect(self.toggle_connection)
        tb.addWidget(self.conn_btn)
        spacer = QWidget()
        spacer.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Preferred)
        tb.addWidget(spacer)
        self.tx_badge = QLabel()
        tb.addWidget(self.tx_badge)
        self.conn_label = QLabel("  not connected  ")
        tb.addWidget(self.conn_label)

        self.channel = ChannelModel()             # simulated propagation (simulator mode)
        self.channel.changed.connect(self._apply_channel)
        self.channel_views = []                   # refreshed when the TX settings change
        self.output = OutputFolder(R.DEFAULT_DIR)  # where every tab saves
        self.tabs = QTabWidget()
        self.tx_tab = TxTab(self)
        self.channel_tab = ChannelTab(self)
        self.channel_views.append(self.channel_tab)
        self.rx_tab = RxTab(self)
        self.spectrum_tab = SpectrumTab(self)
        self.device_tab = DeviceTab(self)
        self.tabs.addTab(self.tx_tab, "Transmit")
        self.tabs.addTab(self.channel_tab, "Channel")
        self.tabs.setTabToolTip(1, "Simulated propagation TX -> RX (simulator mode only)")
        self.tabs.setTabVisible(1, False)
        self.tabs.addTab(self.rx_tab, "Receive")
        self.tabs.addTab(self.spectrum_tab, "Spectrum analyzer")
        self.tabs.addTab(self.device_tab, "Device")
        self.setCentralWidget(self.tabs)
        self.tx_state_changed.connect(self._on_tx_state)
        self._save_on_close = True
        self._build_menu()

        self._timer = QTimer(self)
        self._timer.setInterval(1000)
        self._timer.timeout.connect(self.device_tab.refresh)
        self._timer.start()

        self._wanted_tab = None
        self.load_settings()
        self.scan(select=initial_uri)
        QTimer.singleShot(100, self, lambda: self._auto_connect(initial_uri))
        self._on_tx_state()

    # ------------------------------------------------------------- menu
    def _build_menu(self) -> None:
        from .rx_tab import DECODE_TIP
        m = self.menuBar().addMenu("&File")
        m.setToolTipsVisible(True)
        self.act_decode = m.addAction("&Decode a recording...", self._decode_recording)
        self.act_decode.setShortcut(QKeySequence.Open)
        self.act_decode.setToolTip(DECODE_TIP)
        self.rx_tab.decoding_changed.connect(self._on_decoding)
        m.addSeparator()
        act = m.addAction("&Output folder...", lambda: self.output.browse(self))
        act.setToolTip("Where every tab saves recordings, demodulated frames and decoded files")
        act = m.addAction("Open output &folder", self.output.open)
        act.setToolTip("Open the output folder in the file explorer")
        m.addSeparator()
        act = m.addAction("&Reset settings...", self.reset_settings)
        act.setToolTip("Forget the saved settings: the next start uses the defaults")
        m.addSeparator()
        act = m.addAction("&Quit", self.close)
        act.setShortcut(QKeySequence("Ctrl+Q"))
        self.act_quit = act

        r = self.menuBar().addMenu("&Run")
        r.setToolTipsVisible(True)
        self.act_start_stop = r.addAction("&Start / stop", self.start_stop_current)
        self.act_start_stop.setShortcut(QKeySequence("F5"))
        self.act_start_stop.setToolTip("Start or stop the current tab: TX, RX or the analyzer")
        self.act_single = r.addAction("Single s&weep (Spectrum analyzer)", self.single_sweep)
        self.act_single.setShortcut(QKeySequence("F6"))
        self.act_record = r.addAction("&Record raw IQ on / off", self.record_current)
        self.act_record.setShortcut(QKeySequence("Ctrl+R"))
        self.act_record.setToolTip("In the Receive or Spectrum analyzer tab")
        r.addSeparator()
        self.act_stop_tx = r.addAction("Stop &transmitting", self.stop_tx)
        self.act_stop_tx.setShortcut(QKeySequence("Esc"))
        self.act_stop_tx.setToolTip("From any tab")
        for btn, act in ((self.tx_tab.start_btn, self.act_start_stop),
                         (self.tx_tab.stop_btn, self.act_stop_tx),
                         (self.rx_tab.start_btn, self.act_start_stop),
                         (self.rx_tab.stop_btn, self.act_start_stop),
                         (self.rx_tab.rec_btn, self.act_record),
                         (self.spectrum_tab.run_btn, self.act_start_stop),
                         (self.spectrum_tab.stop_btn, self.act_start_stop),
                         (self.spectrum_tab.single_btn, self.act_single),
                         (self.spectrum_tab.rec_btn, self.act_record)):
            key = act.shortcut().toString(QKeySequence.NativeText)
            tip = btn.toolTip()
            btn.setToolTip(f"{tip}\n\nShortcut: {key}" if tip else f"Shortcut: {key}")

    def _run_buttons(self):
        """(start, stop) buttons of the current tab, or None."""
        tab = self.tabs.currentWidget()
        start = getattr(tab, "start_btn", None) or getattr(tab, "run_btn", None)
        stop = getattr(tab, "stop_btn", None)
        return (start, stop) if start is not None and stop is not None else None

    def start_stop_current(self) -> None:
        btns = self._run_buttons()
        if btns is None:
            self.status("F5 starts / stops in the Transmit, Receive and Spectrum analyzer tabs.")
            return
        start, stop = btns
        if stop.isEnabled():
            stop.click()
        elif start.isEnabled():
            start.click()
        else:
            self.status("Cannot start: see the Checks box for what to fix.", error=True)

    def single_sweep(self) -> None:
        sa = self.spectrum_tab
        self.tabs.setCurrentWidget(sa)
        if sa.single_btn.isEnabled():
            sa.single_btn.click()

    def record_current(self) -> None:
        btn = getattr(self.tabs.currentWidget(), "rec_btn", None)
        if btn is None:
            self.status("Ctrl+R records in the Receive and Spectrum analyzer tabs.")
        elif btn.isEnabled():
            btn.click()

    def stop_tx(self) -> None:
        if self.tx_tab.stop_btn.isEnabled():
            self.tx_tab.stop_btn.click()

    def _decode_recording(self) -> None:
        if not self.rx_tab.is_decoding():
            self.tabs.setCurrentWidget(self.rx_tab)   # the results show in the Receive tab
        self.rx_tab.decode_recording()

    def _on_decoding(self, on: bool) -> None:
        self.act_decode.setText("&Stop decoding" if on else "&Decode a recording...")

    def reset_settings(self) -> None:
        if QMessageBox.question(
                self, "Reset settings",
                "Forget all saved settings? The app keeps its current settings until you "
                "close it; the next start uses the defaults.") != QMessageBox.Yes:
            return
        P.store().clear()
        self._save_on_close = False
        self.status("Saved settings cleared: the next start uses the defaults.")

    # ------------------------------------------------------------- settings
    def _persisted_tabs(self):
        return (("tx", self.tx_tab), ("rx", self.rx_tab), ("spectrum", self.spectrum_tab),
                ("channel_view", self.channel_tab))

    def load_settings(self) -> None:
        """Restore what the user had set last time (see ui/persist.py)."""
        qs = P.store()
        try:
            if int(qs.value("version", 0)) != P.VERSION:
                return
        except (TypeError, ValueError):
            return
        geom = qs.value("window/geometry")
        if geom is not None:
            self.restoreGeometry(geom)
        try:
            self.channel.set(P.channel_from_json(qs.value("channel/config", "{}")))
        except (TypeError, ValueError):
            pass
        folder = qs.value("output/dir") or qs.value("rx/out_dir")   # older saves: one per tab
        if folder:
            self.output.set(str(folder))
        for group, tab in self._persisted_tabs():
            P.load_tab(qs, group, tab)
        self._wanted_tab = qs.value("window/tab")
        self._select_wanted_tab()

    def save_settings(self) -> None:
        qs = P.store()
        qs.clear()
        qs.setValue("version", P.VERSION)
        qs.setValue("window/geometry", self.saveGeometry())
        qs.setValue("window/tab", self.tabs.tabText(self.tabs.currentIndex()))
        qs.setValue("channel/config", P.channel_to_json(self.channel.cfg))
        qs.setValue("output/dir", self.output.text())
        for group, tab in self._persisted_tabs():
            P.save_tab(qs, group, tab)
        qs.sync()

    def _select_wanted_tab(self) -> None:
        for i in range(self.tabs.count()):
            if self.tabs.tabText(i) == self._wanted_tab and self.tabs.isTabVisible(i):
                self.tabs.setCurrentIndex(i)
                self._wanted_tab = None
                return

    # ------------------------------------------------------------- helpers
    @property
    def limits(self) -> HwLimits:
        return self.radio.limits if self.radio is not None else self._default_limits

    def status(self, msg: str, error: bool = False, ms: int = 8000) -> None:
        self.statusBar().setStyleSheet("color: #ff6b6b" if error else "")
        self.statusBar().showMessage(msg, ms)

    def claim_rx(self, owner) -> None:
        """The RX chain can serve one consumer at a time (one LO, one stream)."""
        for tab in (self.rx_tab, self.spectrum_tab):
            if tab is not owner and tab.is_running():
                tab.stop()
                self.status(f"Stopped {self.tabs.tabText(self.tabs.indexOf(tab))}: the receiver "
                            "is now used by another tab.")

    def _apply_channel(self, cfg) -> None:
        if self.radio is not None and getattr(self.radio, "simulated", False):
            self.radio.set_channel(cfg)

    def tx_settings_changed(self) -> None:
        """The TX waveform / settings changed: refresh what depends on them."""
        for v in self.channel_views:
            v.update_info()

    def show_channel_tab(self) -> None:
        self.tabs.setCurrentWidget(self.channel_tab)

    def rx_running_fs(self) -> float | None:
        return self.rx_tab.running_fs() or self.spectrum_tab.running_fs()

    def _on_tx_state(self) -> None:
        on = self.radio is not None and self.radio.tx_active
        self.tx_badge.setText("  ● TX ON  " if on else "")
        self.tx_badge.setStyleSheet("background:#8b1d1d; color:white; font-weight:bold;"
                                    " border-radius:4px" if on else "")
        self.rx_tab.validate()
        self.spectrum_tab.validate()
        self.device_tab.refresh()

    # ---------------------------------------------------------- connection
    def scan(self, select: str | None = None) -> None:
        QGuiApplication.setOverrideCursor(Qt.WaitCursor)
        try:
            found = scan_devices()
        finally:
            QGuiApplication.restoreOverrideCursor()
        self._found_hw = bool(found)
        cur = select or self.uri.currentText()
        self.uri.clear()
        for uri, desc in found:
            self.uri.addItem(f"{uri}", uri)
            self.uri.setItemData(self.uri.count() - 1, desc, Qt.ToolTipRole)
        for extra in ("ip:192.168.2.1", "sim:"):
            if all(self.uri.itemText(i) != extra for i in range(self.uri.count())):
                self.uri.addItem(extra)
        if cur:
            self.uri.setCurrentText(cur)
        self.status(f"Found {len(found)} device(s)" + (": " + ", ".join(d for _, d in found)
                                                       if found else
                                                       " - use 'sim:' for the simulator"))

    def _auto_connect(self, initial_uri: str | None) -> None:
        """Start-up: the requested device, else the first Pluto found, else the simulator."""
        if self.radio is not None:            # already connected (by hand or a 2nd call)
            return
        uri = initial_uri
        if uri is None and self._found_hw:
            uri = next((self.uri.itemText(i) for i in range(self.uri.count())
                        if self.uri.itemText(i).startswith(("usb:", "ip:"))), None)
        if uri and is_sim_uri(uri):
            self.uri.setCurrentText("sim:")
            self.connect_device(quiet=True)
            self.status("Simulator mode (requested with --sim).", ms=20000)
            return
        if uri:
            self.uri.setCurrentText(uri)
            error = self.connect_device(quiet=True)
            if error is None:
                return
            reason = f"Could not open {uri} ({error.splitlines()[0]})"
        else:
            reason = "No Pluto found"
        self.uri.setCurrentText("sim:")
        self.connect_device(quiet=True)
        self.status(f"{reason}: running in simulator mode. Plug in the Pluto, then "
                    "Disconnect > Scan > Connect to use the hardware.", ms=20000)

    def toggle_connection(self) -> None:
        if self.radio is None:
            self.connect_device()
        else:
            self.disconnect_device()

    def connect_device(self, quiet: bool = False) -> str | None:
        """Open the device in the URI box. Returns None, or the error text (shown in a
        dialog unless quiet)."""
        uri = self.uri.currentText().strip()
        QGuiApplication.setOverrideCursor(Qt.WaitCursor)
        try:
            radio = open_radio(uri)
        except (DeviceError, Exception) as exc:
            QGuiApplication.restoreOverrideCursor()
            if not quiet:
                QMessageBox.critical(self, "Connect", str(exc))
            return str(exc) or type(exc).__name__
        QGuiApplication.restoreOverrideCursor()
        self.radio = radio
        self._apply_channel(self.channel.cfg)
        info = radio.info()
        self.conn_label.setText(f"  {info.get('Model', '?')}  ")
        self.conn_btn.setText("Disconnect")
        self.uri.setEnabled(False)
        for tab in (self.tx_tab, self.channel_tab, self.rx_tab, self.spectrum_tab,
                    self.device_tab):
            tab.on_device_changed(radio)
        self.sim_mode = is_sim_uri(uri)
        self.tabs.setTabVisible(self.tabs.indexOf(self.channel_tab),
                                getattr(radio, "simulated", False))
        self.setWindowTitle(TITLE + ("  [SIMULATOR]" if self.sim_mode else ""))
        self.conn_label.setStyleSheet("background:#6b4e16; color:white; border-radius:4px"
                                      if self.sim_mode else "")
        self.status(f"Connected to {info.get('Model')} ({uri})")
        if self._wanted_tab:
            self._select_wanted_tab()
        self._on_tx_state()
        return None

    def disconnect_device(self) -> None:
        for tab in (self.tx_tab, self.rx_tab, self.spectrum_tab):
            tab.shutdown()
        if self.radio is not None:
            try:
                self.radio.close()
            except Exception:
                pass
        self.radio = None
        self.conn_btn.setText("Connect")
        self.conn_label.setText("  not connected  ")
        self.conn_label.setStyleSheet("")
        self.sim_mode = False
        self.setWindowTitle(TITLE)
        self.uri.setEnabled(True)
        for tab in (self.tx_tab, self.channel_tab, self.rx_tab, self.spectrum_tab,
                    self.device_tab):
            tab.on_device_changed(None)
        self.tabs.setTabVisible(self.tabs.indexOf(self.channel_tab), False)
        self._on_tx_state()

    def closeEvent(self, event) -> None:
        if self._save_on_close:
            self.save_settings()
        self.disconnect_device()
        super().closeEvent(event)
