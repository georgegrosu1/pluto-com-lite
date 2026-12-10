"""Main window: device connection, tabs, RX ownership arbitration."""

from __future__ import annotations

from PySide6.QtCore import Qt, QTimer, Signal
from PySide6.QtGui import QAction, QGuiApplication
from PySide6.QtWidgets import (QComboBox, QLabel, QMainWindow, QMessageBox, QPushButton,
                               QSizePolicy, QTabWidget, QToolBar, QWidget)

from ..device import DeviceError, open_radio, scan_devices
from ..limits import HwLimits
from .device_tab import DeviceTab
from .rx_tab import RxTab
from .spectrum_tab import SpectrumTab
from .tx_tab import TxTab


class MainWindow(QMainWindow):
    tx_state_changed = Signal()

    def __init__(self, initial_uri: str | None = None):
        super().__init__()
        self.setWindowTitle("pluto-com-lite - ADALM-PLUTO transceiver & spectrum analyzer")
        self.resize(1500, 950)
        self.radio = None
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

        self.tabs = QTabWidget()
        self.tx_tab = TxTab(self)
        self.rx_tab = RxTab(self)
        self.spectrum_tab = SpectrumTab(self)
        self.device_tab = DeviceTab(self)
        self.tabs.addTab(self.tx_tab, "Transmit")
        self.tabs.addTab(self.rx_tab, "Receive")
        self.tabs.addTab(self.spectrum_tab, "Spectrum analyzer")
        self.tabs.addTab(self.device_tab, "Device")
        self.setCentralWidget(self.tabs)
        self.tx_state_changed.connect(self._on_tx_state)

        self._timer = QTimer(self)
        self._timer.setInterval(1000)
        self._timer.timeout.connect(self.device_tab.refresh)
        self._timer.start()

        self.scan(select=initial_uri)
        if initial_uri:
            QTimer.singleShot(100, self.connect_device)
        elif self.uri.count() and self.uri.itemText(0).startswith(("usb:", "ip:")) \
                and self._found_hw:
            QTimer.singleShot(100, self.connect_device)
        self._on_tx_state()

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

    def toggle_connection(self) -> None:
        if self.radio is None:
            self.connect_device()
        else:
            self.disconnect_device()

    def connect_device(self) -> None:
        uri = self.uri.currentText().strip()
        QGuiApplication.setOverrideCursor(Qt.WaitCursor)
        try:
            radio = open_radio(uri)
        except (DeviceError, Exception) as exc:
            QGuiApplication.restoreOverrideCursor()
            QMessageBox.critical(self, "Connect", str(exc))
            return
        QGuiApplication.restoreOverrideCursor()
        self.radio = radio
        info = radio.info()
        self.conn_label.setText(f"  {info.get('Model', '?')}  ")
        self.conn_btn.setText("Disconnect")
        self.uri.setEnabled(False)
        for tab in (self.tx_tab, self.rx_tab, self.spectrum_tab, self.device_tab):
            tab.on_device_changed(radio)
        self.status(f"Connected to {info.get('Model')} ({uri})")
        self._on_tx_state()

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
        self.uri.setEnabled(True)
        for tab in (self.tx_tab, self.rx_tab, self.spectrum_tab, self.device_tab):
            tab.on_device_changed(None)
        self._on_tx_state()

    def closeEvent(self, event) -> None:
        self.disconnect_device()
        super().closeEvent(event)
