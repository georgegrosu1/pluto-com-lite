"""Transmit tab: RF settings, signal generator / packet modem, live validation."""

from __future__ import annotations

import os
import random
import tempfile

import numpy as np
import pyqtgraph as pg
from PySide6.QtCore import Qt, QUrl, Signal
from PySide6.QtGui import QGuiApplication, QPixmap
from PySide6.QtWidgets import (QComboBox, QFileDialog, QFormLayout, QGroupBox, QHBoxLayout,
                               QLabel, QLineEdit, QMessageBox, QPlainTextEdit, QPushButton,
                               QRadioButton, QScrollArea, QSizePolicy, QSpinBox, QSplitter,
                               QStackedWidget,
                               QVBoxLayout, QWidget)

from .. import limits as L
from .. import media
from ..device import DeviceError
from ..dsp import fec as FEC
from ..dsp import framing as fr
from ..dsp import signals as sig
from ..dsp import spectrum as sp
from ..dsp.modem import make_modulator
from ..workers import TxStreamWorker
from .common import (IssuesView, ModemParamsWidget, debounce, labeled_check, set_range_keep,
                     spin, stat_label, with_actions)

# Settings kept between sessions (ui/persist.py), in restore order.
PERSIST = ("lo", "fs", "bw_auto", "bw", "att", "level", "kind", "src_text", "src_file", "text",
           "file_path", "media_type", "txt_zlib", "img_dim", "img_fmt", "img_q", "img_gray",
           "aud_rate", "aud_codec", "aud_len", "aud_norm", "raw_zlib", "fec", "interleave",
           "modem", "mode", "gap", "tone_f", "tt_f1", "tt_f2", "noise_bw", "chirp_bw", "chirp_T")

SIGNALS = ("Data packets", "CW tone", "Two-tone", "Band-limited noise", "Linear chirp")
APPROX_FULL_SCALE_DBM = 5.0     # rough Pluto CW output at 0 dBFS / 0 dB attenuation
MAX_WAVEFORM_SAMPLES = 1 << 24  # 16.8 M complex64 samples = 134 MB held in memory
FILE_FILTER = ("All supported (*.txt *.md *.csv *.json *.log *.xml *.html *.jpg *.jpeg *.png "
               "*.bmp *.gif *.webp *.tif *.tiff *.wav *.flac *.ogg *.mp3 *.aif *.aiff);;"
               "Text (*.txt *.md *.csv *.json *.log *.xml *.html *.py *.ini *.yaml);;"
               "Images (*.jpg *.jpeg *.png *.bmp *.gif *.webp *.tif *.tiff);;"
               "Sound (*.wav *.flac *.ogg *.mp3 *.aif *.aiff *.au);;"
               "Any file (*)")


class TxTab(QWidget):
    settings_changed = Signal()                  # any TX setting (before regenerating)
    PERSIST = PERSIST

    @staticmethod
    def persist_skip(name: str, value) -> bool:
        """Do not restore a file that has been moved or deleted since."""
        return name == "file_path" and bool(value) and not os.path.isfile(str(value))

    def __init__(self, app):
        super().__init__()
        self.app = app
        self.worker: TxStreamWorker | None = None
        self.waveform: sig.Waveform | None = None
        self.issues: list[L.Issue] = []
        self._media_cache: tuple[tuple, media.Encoded] | None = None
        self._encoded: media.Encoded | None = None
        self._player = None
        self._build()
        self._regen = debounce(self, 250, self.regenerate)
        self._regen.start()

    # ------------------------------------------------------------------ UI
    def _build(self) -> None:
        lim = L.HwLimits()
        left = QWidget()
        lv = QVBoxLayout(left)

        rf = QGroupBox("RF front-end (TX)")
        f = QFormLayout(rf)
        self.lo = spin(lim.tx_lo_min / 1e6, lim.tx_lo_max / 1e6, 433.92, 6, 0.1, "MHz",
                       "TX local oscillator (carrier) frequency")
        self.fs = spin(0.521, 61.44, 1.0, 6, 0.1, "MSPS",
                       "Baseband sample rate (shared with RX on the AD936x)")
        self.bw = spin(0.2, 40, 1.0, 3, 0.1, "MHz", "Analog TX low-pass (reconstruction) filter")
        self.bw_auto = labeled_check("Auto", True, "BW = 1.25 x occupied bandwidth, <= fs")
        bw_row = QHBoxLayout()
        bw_row.addWidget(self.bw, 1)
        bw_row.addWidget(self.bw_auto)
        self.att = spin(-89.75, 0, -40, 2, 0.25, "dB",
                        "Hardware TX attenuation (0 = maximum output)")
        self.level = spin(-60, 6, -3, 1, 0.5, "dBFS",
                          "Digital peak level of the waveform (0 dBFS = DAC full scale)")
        f.addRow("Carrier (LO)", self.lo)
        f.addRow("Sample rate", self.fs)
        f.addRow("RF bandwidth", bw_row)
        f.addRow("Attenuation", self.att)
        f.addRow("Digital peak level", self.level)
        lv.addWidget(rf)

        sg = QGroupBox("Signal")
        sv = QVBoxLayout(sg)
        self.kind = QComboBox()
        self.kind.addItems(SIGNALS)
        sv.addWidget(self.kind)
        self.pages = QStackedWidget()
        sv.addWidget(self.pages)
        lv.addWidget(sg)

        # data page: payload -> source encoding -> channel coding -> modulation
        dp = QWidget()
        dv = QVBoxLayout(dp)
        dv.setContentsMargins(0, 0, 0, 0)

        pg_ = QGroupBox("1. Payload")
        pv = QVBoxLayout(pg_)
        src = QHBoxLayout()
        self.src_text = QRadioButton("Typed message")
        self.src_file = QRadioButton("File (text / image / sound / any)")
        self.src_text.setChecked(True)
        src.addWidget(self.src_text)
        src.addWidget(self.src_file)
        src.addStretch(1)
        pv.addLayout(src)
        self.text = QPlainTextEdit("Hello from ADALM-PLUTO!")
        self.text.setMaximumHeight(80)
        pv.addWidget(self.text)
        frow = QHBoxLayout()
        self.file_path = QLineEdit()
        self.file_path.setPlaceholderText("Select a text file, image, sound file or any file")
        browse = QPushButton("Browse...")
        browse.clicked.connect(self._browse)
        frow.addWidget(self.file_path, 1)
        frow.addWidget(browse)
        pv.addLayout(frow)
        trow = QFormLayout()
        self.media_type = QComboBox()
        self.media_type.addItems(["Auto (from extension)", "Text", "Image", "Audio",
                                  "Raw file (bytes as-is)"])
        self.media_type.setToolTip("How the file is source-encoded before transmission")
        trow.addRow("Treat file as", self.media_type)
        pv.addLayout(trow)
        dv.addWidget(pg_)

        eg = QGroupBox("2. Source encoding")
        ev = QVBoxLayout(eg)
        self.enc_pages = QStackedWidget()
        # 0: typed message
        mp = QLabel("Typed messages are sent as plain UTF-8 text.")
        mp.setWordWrap(True)
        mp.setStyleSheet("color: #9aa3b2")
        self.enc_pages.addWidget(mp)
        # 1: text file
        tpw = QWidget()
        tpf = QFormLayout(tpw)
        tpf.setContentsMargins(0, 0, 0, 0)
        self.txt_zlib = labeled_check("Compress (zlib)", True, "Lossless; text typically shrinks "
                                                                "2-4x")
        tpf.addRow(self.txt_zlib)
        self.enc_pages.addWidget(tpw)
        # 2: image
        ipw = QWidget()
        ipf = QFormLayout(ipw)
        ipf.setContentsMargins(0, 0, 0, 0)
        self.img_dim = QSpinBox()
        self.img_dim.setRange(16, 4096)
        self.img_dim.setValue(320)
        self.img_dim.setSingleStep(16)
        self.img_dim.setSuffix(" px")
        self.img_dim.setToolTip("Longest side after scaling (aspect ratio kept)")
        self.img_fmt = QComboBox()
        self.img_fmt.addItems(media.IMAGE_FORMATS)
        self.img_fmt.setToolTip("JPEG / WebP: lossy, small. PNG: lossless, large.")
        self.img_q = QSpinBox()
        self.img_q.setRange(1, 100)
        self.img_q.setValue(60)
        self.img_q.setToolTip("Lossy quality: lower = smaller file, more artefacts")
        self.img_gray = labeled_check("Grayscale", False, "Drop colour (about 1/3 smaller)")
        ipf.addRow("Max size", self.img_dim)
        ipf.addRow("Format", self.img_fmt)
        ipf.addRow("Quality", self.img_q)
        ipf.addRow(self.img_gray)
        self.enc_pages.addWidget(ipw)
        # 3: audio
        apw = QWidget()
        apf = QFormLayout(apw)
        apf.setContentsMargins(0, 0, 0, 0)
        self.aud_rate = QComboBox()
        self.aud_rate.addItems([f"{r} Hz" for r in media.AUDIO_RATES])
        self.aud_rate.setToolTip("Audio bandwidth = rate / 2 (8 kHz = telephone quality)")
        self.aud_codec = QComboBox()
        self.aud_codec.addItems(media.AUDIO_CODECS)
        self.aud_codec.setToolTip("IMA ADPCM: 4 bits/sample, smallest.\n"
                                  "mu-law: 8-bit logarithmic (telephony).\n"
                                  "PCM: linear 8 or 16 bits.")
        self.aud_len = spin(0.5, 600, 10, 1, 1, "s", "Longer files are cut to this duration")
        self.aud_norm = labeled_check("Normalize level", True, "Scale the peak to -0.2 dBFS")
        apf.addRow("Sample rate", self.aud_rate)
        apf.addRow("Codec", self.aud_codec)
        apf.addRow("Max duration", self.aud_len)
        apf.addRow(self.aud_norm)
        self.enc_pages.addWidget(apw)
        # 4: raw file
        rpw = QWidget()
        rpf = QFormLayout(rpw)
        rpf.setContentsMargins(0, 0, 0, 0)
        self.raw_zlib = labeled_check("Compress (zlib)", True, "Lossless; skipped automatically "
                                                                "when it does not help")
        rpf.addRow(self.raw_zlib)
        self.enc_pages.addWidget(rpw)
        ev.addWidget(self.enc_pages)
        prow = QHBoxLayout()
        self.preview_img = QLabel()
        self.preview_img.setAlignment(Qt.AlignCenter)
        self.preview_img.setStyleSheet("background: #15171c; border: 1px solid #2f3542;")
        self.preview_img.setMinimumHeight(120)
        self.preview_img.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
        self.preview_img.hide()
        prow.addWidget(self.preview_img, 1)
        ev.addLayout(prow)
        self.play_btn = QPushButton("▶  Play encoded audio")
        self.play_btn.setToolTip("Hear the audio exactly as the receiver will rebuild it")
        self.play_btn.clicked.connect(self._play_preview)
        self.play_btn.hide()
        ev.addWidget(self.play_btn)
        self.enc_info = QLabel("")
        self.enc_info.setWordWrap(True)
        self.enc_info.setStyleSheet("color: #9aa3b2")
        ev.addWidget(self.enc_info)
        dv.addWidget(eg)

        cg = QGroupBox("3. Channel coding")
        cfm = QFormLayout(cg)
        self.fec = QComboBox()
        self.fec.addItems([FEC.FEC_NAMES[c] for c in sorted(FEC.FEC_NAMES)])
        self.fec.setToolTip("Forward error correction of every frame body (the header is "
                            "always Golay-protected and tells the receiver which code is used).\n"
                            "Repetition 3: rate 1/3, soft combining (+4.8 dB).\n"
                            "Hamming (7,4): rate 4/7, fixes 1 bit per 7.\n"
                            "Golay (24,12): rate 1/2, fixes 3 bits per 24.")
        self.interleave = labeled_check("Interleave", True, "Spread each codeword over the "
                                                            "frame so bursts of errors stay "
                                                            "correctable")
        cfm.addRow("FEC", self.fec)
        cfm.addRow(self.interleave)
        self.fec_info = QLabel("")
        self.fec_info.setWordWrap(True)
        self.fec_info.setStyleSheet("color: #9aa3b2")
        cfm.addRow(self.fec_info)
        dv.addWidget(cg)

        self.modem = ModemParamsWidget("4. Modulation", rx=False)
        dv.addWidget(self.modem)
        mrow = QFormLayout()
        self.mode = QComboBox()
        self.mode.addItems(["Repeat continuously (cyclic buffer)", "Send once (streamed)"])
        self.gap = spin(0.1, 1000, 5, 1, 1, "ms", "Silence between frames")
        mrow.addRow("Transmission", self.mode)
        mrow.addRow("Gap between frames", self.gap)
        dv.addLayout(mrow)
        self.pages.addWidget(dp)

        tp = QWidget()
        tf = QFormLayout(tp)
        self.tone_f = spin(-40000, 40000, 100, 3, 10, "kHz", "Tone offset from the carrier")
        tf.addRow("Offset", self.tone_f)
        self.pages.addWidget(tp)

        ttp = QWidget()
        ttf = QFormLayout(ttp)
        self.tt_f1 = spin(-40000, 40000, 100, 3, 10, "kHz")
        self.tt_f2 = spin(-40000, 40000, 150, 3, 10, "kHz")
        ttf.addRow("Tone 1 offset", self.tt_f1)
        ttf.addRow("Tone 2 offset", self.tt_f2)
        self.pages.addWidget(ttp)

        np_ = QWidget()
        nf = QFormLayout(np_)
        self.noise_bw = spin(1, 60000, 200, 1, 10, "kHz", "Two-sided noise bandwidth")
        nf.addRow("Bandwidth", self.noise_bw)
        self.pages.addWidget(np_)

        cp = QWidget()
        cf = QFormLayout(cp)
        self.chirp_bw = spin(1, 60000, 400, 1, 10, "kHz")
        self.chirp_T = spin(0.1, 1000, 10, 2, 1, "ms")
        cf.addRow("Sweep bandwidth", self.chirp_bw)
        cf.addRow("Period", self.chirp_T)
        self.pages.addWidget(cp)

        info = QGroupBox("Derived")
        inf = QFormLayout(info)
        self.i_occ = stat_label()
        self.i_papr = stat_label()
        self.i_buf = stat_label()
        self.i_pwr = stat_label()
        self.i_link = stat_label()
        for lbl in (self.i_occ, self.i_papr, self.i_buf, self.i_pwr, self.i_link):
            lbl.setWordWrap(True)
        inf.addRow("Payload on air", self.i_link)
        inf.addRow("Occupied bandwidth", self.i_occ)
        inf.addRow("PAPR / RMS level", self.i_papr)
        inf.addRow("Buffer", self.i_buf)
        inf.addRow("Output power", self.i_pwr)
        lv.addWidget(info)

        self.issues_view = IssuesView()
        self.issues_view.applyFixes.connect(self.apply_fixes)
        lv.addWidget(self.issues_view)

        btns = QHBoxLayout()
        self.start_btn = QPushButton("▶  Start TX")
        self.stop_btn = QPushButton("■  Stop TX")
        self.start_btn.setStyleSheet("QPushButton:enabled { background: #8b1d1d; font-weight: bold; }")
        self.start_btn.clicked.connect(self.start)
        self.stop_btn.clicked.connect(self.stop)
        btns.addWidget(self.start_btn)
        btns.addWidget(self.stop_btn)
        self.status = QLabel("TX idle")
        self.status.setWordWrap(True)
        lv.addStretch(1)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setWidget(left)
        scroll.setMinimumWidth(430)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)   # fit the column width

        # preview plots
        right = QSplitter(Qt.Vertical)
        self.spec_plot = pg.PlotWidget(title="Baseband spectrum of the waveform (before DAC)")
        self.spec_plot.setLabel("bottom", "Offset from carrier", "Hz")
        self.spec_plot.setLabel("left", "Power", "dBFS")
        self.spec_plot.showGrid(x=True, y=True, alpha=0.25)
        self.spec_curve = self.spec_plot.plot(pen=pg.mkPen("#4cc2ff", width=1.2))
        self.nyq_lines = [pg.InfiniteLine(angle=90, pen=pg.mkPen("#ff6b6b", style=Qt.DashLine),
                                          label=t, labelOpts={"color": "#ff6b6b", "position": 0.9})
                          for t in ("-fs/2", "+fs/2")]
        self.bw_region = pg.LinearRegionItem(movable=False, brush=pg.mkBrush(255, 193, 69, 25),
                                             pen=pg.mkPen("#ffc145"))
        for it in self.nyq_lines + [self.bw_region]:
            self.spec_plot.addItem(it)
        self.time_plot = pg.PlotWidget(title="Waveform (I / Q / |x|)")
        self.time_plot.setLabel("bottom", "Time", "s")
        self.time_plot.addLegend()
        self.ti = self.time_plot.plot(pen=pg.mkPen("#4cc2ff"), name="I")
        self.tq = self.time_plot.plot(pen=pg.mkPen("#f78c6c"), name="Q")
        self.te = self.time_plot.plot(pen=pg.mkPen("#c3e88d", width=1.5), name="|x|")
        right.addWidget(self.spec_plot)
        right.addWidget(self.time_plot)
        right.setSizes([500, 300])

        root = QHBoxLayout(self)
        split = QSplitter(Qt.Horizontal)
        split.addWidget(with_actions(scroll, btns, self.status))
        split.addWidget(right)
        split.setSizes([460, 900])
        root.addWidget(split)

        self.kind.currentIndexChanged.connect(self.pages.setCurrentIndex)
        for w in (self.lo, self.fs, self.bw, self.att, self.level, self.tone_f, self.tt_f1,
                  self.tt_f2, self.noise_bw, self.chirp_bw, self.chirp_T, self.gap):
            w.valueChanged.connect(self._changed)
        for w in (self.kind, self.mode):
            w.currentIndexChanged.connect(self._changed)
        self.bw_auto.toggled.connect(self._changed)
        self.text.textChanged.connect(self._changed)
        self.file_path.textChanged.connect(self._changed)
        self.src_text.toggled.connect(self._changed)
        self.modem.changed.connect(self._changed)
        for w in (self.media_type, self.img_fmt, self.aud_rate, self.aud_codec, self.fec):
            w.currentIndexChanged.connect(self._changed)
        for w in (self.img_dim, self.img_q, self.aud_len):
            w.valueChanged.connect(self._changed)
        for w in (self.txt_zlib, self.raw_zlib, self.img_gray, self.aud_norm, self.interleave):
            w.toggled.connect(self._changed)
        self._set_running(False)

    # ------------------------------------------------------------- device
    def on_device_changed(self, radio) -> None:
        if radio is None:
            self._set_running(False)
            self.start_btn.setEnabled(False)
            return
        lim = radio.limits
        set_range_keep(self.lo, lim.tx_lo_min / 1e6, lim.tx_lo_max / 1e6)
        set_range_keep(self.bw, lim.tx_bw_min / 1e6, lim.tx_bw_max / 1e6)
        set_range_keep(self.fs, lim.fs_min / 1e6, lim.fs_max / 1e6)
        self._set_running(False)
        self._changed()

    def _set_running(self, on: bool) -> None:
        radio = self.app.radio
        self.start_btn.setEnabled(not on and radio is not None and not L.has_errors(self.issues))
        self.stop_btn.setEnabled(on)
        for w in (self.lo, self.fs, self.bw, self.bw_auto, self.att, self.kind, self.pages,
                  self.mode):
            w.setEnabled(not on)

    # ---------------------------------------------------------- generation
    def _browse(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self, "File to transmit", "", FILE_FILTER)
        if path:
            self.file_path.setText(path)
            self.src_file.setChecked(True)

    def _changed(self) -> None:
        self._regen.start()
        self.settings_changed.emit()

    def encode_settings(self) -> media.EncodeSettings:
        mtype = self._file_media_type()
        return media.EncodeSettings(
            compress=(self.txt_zlib if mtype == media.MEDIA_TEXT else self.raw_zlib).isChecked(),
            img_max_dim=self.img_dim.value(), img_gray=self.img_gray.isChecked(),
            img_format=self.img_fmt.currentText(), img_quality=self.img_q.value(),
            audio_rate=media.AUDIO_RATES[self.aud_rate.currentIndex()],
            audio_codec=self.aud_codec.currentText(), audio_max_s=self.aud_len.value(),
            audio_normalize=self.aud_norm.isChecked())

    def _file_media_type(self) -> int:
        i = self.media_type.currentIndex()
        if i == 0:
            return media.detect_type(self.file_path.text().strip())
        return (media.MEDIA_TEXT, media.MEDIA_IMAGE, media.MEDIA_AUDIO, media.MEDIA_FILE)[i - 1]

    def _payload(self) -> tuple[int, bytes]:
        """(frame kind, bytes to fragment); updates the source-encoding preview."""
        if not self.src_file.isChecked():
            self.enc_pages.setCurrentIndex(0)
            self._show_preview(None)
            text = self.text.toPlainText()
            if not text:
                raise ValueError("Enter some text to send.")
            data = text.encode("utf-8")
            self.enc_info.setText(f"{len(text)} characters = {len(data)} bytes")
            return fr.KIND_TEXT, data
        mtype = self._file_media_type()
        self.enc_pages.setCurrentIndex(1 + mtype)
        path = self.file_path.text().strip()
        if not path or not os.path.isfile(path):
            self._show_preview(None)
            self.enc_info.setText("")
            raise ValueError("Select an existing file to send.")
        settings = self.encode_settings()
        st = os.stat(path)
        key = (path, st.st_mtime, st.st_size, mtype, settings.key(mtype))
        if self._media_cache is None or self._media_cache[0] != key:
            QGuiApplication.setOverrideCursor(Qt.WaitCursor)
            try:
                enc = media.encode_file(path, mtype, settings)
            except ValueError:
                self._show_preview(None)
                self.enc_info.setText("")
                raise
            except Exception as exc:          # codec / file errors
                self._show_preview(None)
                self.enc_info.setText("")
                raise ValueError(f"Could not encode the file: {exc}") from exc
            finally:
                QGuiApplication.restoreOverrideCursor()
            self._media_cache = (key, enc)
        enc = self._media_cache[1]
        self._show_preview(enc)
        ratio = enc.original_size / max(1, len(enc.container))
        sizes = f"{_fmt_bytes(enc.original_size)} -> {_fmt_bytes(len(enc.container))}"
        if ratio >= 1.05:
            sizes += f"  ({ratio:.1f}x smaller)"
        self.enc_info.setText(f"{media.MEDIA_NAMES[enc.media_type]}: {enc.summary}\n{sizes}")
        return fr.KIND_FILE, enc.container

    def _show_preview(self, enc: media.Encoded | None) -> None:
        if enc is self._encoded:
            return
        self._encoded = enc
        img = enc.preview.get("image") if enc else None
        if img:
            pm = QPixmap()
            pm.loadFromData(img)
            box_w = max(160, self.enc_info.width() - 4)
            if pm.width() > box_w or pm.height() > 220:
                pm = pm.scaled(box_w, 220, Qt.KeepAspectRatio, Qt.SmoothTransformation)
            self.preview_img.setPixmap(pm)
            self.preview_img.setToolTip("Image as the receiver will get it")
            self.preview_img.show()
        else:
            self.preview_img.clear()
            self.preview_img.hide()
        self.play_btn.setVisible(bool(enc and "pcm" in enc.preview))

    def _play_preview(self) -> None:
        enc = self._encoded
        if not enc or "pcm" not in enc.preview:
            return
        try:
            from PySide6.QtMultimedia import QAudioOutput, QMediaPlayer
        except ImportError:
            QMessageBox.information(self, "Play", "QtMultimedia is not available.")
            return
        path = os.path.join(tempfile.gettempdir(), "pluto_com_lite_preview.wav")
        if self._player is not None:
            self._player.stop()
            self._player.setSource(QUrl())
        with open(path, "wb") as fh:
            fh.write(media.wav_bytes(enc.preview["pcm"], enc.preview["rate"]))
        if self._player is None:
            self._audio_out = QAudioOutput(self)
            self._player = QMediaPlayer(self)
            self._player.setAudioOutput(self._audio_out)
        self._player.setSource(QUrl.fromLocalFile(path))
        self._player.play()

    def regenerate(self) -> None:
        fs = self.fs.value() * 1e6
        kind = self.kind.currentText()
        issues: list[L.Issue] = []
        self.waveform = None
        self.i_link.setText("-")
        try:
            if kind == "Data packets":
                p = self.modem.params()
                self.modem.show_derived(fs)
                code = FEC.FEC_BY_NAME[self.fec.currentText()]
                inter = self.interleave.isChecked() and code != FEC.FEC_NONE
                net = p.bit_rate(fs) * FEC.rate(code)
                self.fec_info.setText(f"code rate {FEC.rate(code):.3g}: "
                                      f"{L.fmt_hz(p.bit_rate(fs))[:-2]}b/s on air -> "
                                      f"{L.fmt_hz(net)[:-2]}b/s of data")
                self.i_link.setText("-")
                if self.modem.rate_ok(fs):
                    k, data = self._payload()
                    frames = fr.fragment(k, data, random.randrange(256), code, inter)
                    mod = make_modulator(p, fs)
                    gap = self.gap.value() * 1e-3
                    n = mod.transmission_samples(frames, gap)
                    if n > MAX_WAVEFORM_SAMPLES:
                        raise ValueError(
                            f"The waveform would need {n / 1e6:.0f} M samples "
                            f"({n / fs:.1f} s at this sample rate; max "
                            f"{MAX_WAVEFORM_SAMPLES / 1e6:.1f} M). Encode the file smaller, "
                            "use fewer samples per symbol, more bits per symbol or a "
                            "lighter FEC.")
                    if len(frames) > 50:
                        QGuiApplication.setOverrideCursor(Qt.WaitCursor)
                    try:
                        iq = mod.transmission(frames, gap)
                    finally:
                        if len(frames) > 50:
                            QGuiApplication.restoreOverrideCursor()
                    secs = len(iq) / fs
                    self.i_link.setText(f"{_fmt_bytes(len(data))} in {len(frames)} frame(s), "
                                        f"{secs:.2f} s per pass "
                                        f"(≈ {len(data) * 8 / secs / 1e3:.1f} kb/s net)")
                    self.waveform = sig.Waveform(
                        iq, p.occupied_bw(fs), f"{self._mod_name(p)} + {self.fec.currentText()}")
            elif kind == "CW tone":
                self.waveform = sig.tones([self.tone_f.value() * 1e3], fs)
            elif kind == "Two-tone":
                self.waveform = sig.tones([self.tt_f1.value() * 1e3, self.tt_f2.value() * 1e3], fs)
            elif kind == "Band-limited noise":
                self.waveform = sig.band_noise(min(self.noise_bw.value() * 1e3, fs), fs)
            else:
                self.waveform = sig.chirp(self.chirp_bw.value() * 1e3,
                                          self.chirp_T.value() * 1e-3, fs)
        except ValueError as exc:
            issues.append(L.Issue(L.ERROR, str(exc), "payload"))

        occ = self.waveform.occupied_bw if self.waveform else (
            self.modem.params().occupied_bw(fs) if kind == "Data packets" else 0)
        if self.bw_auto.isChecked():
            lim = self.app.limits
            auto = min(max(occ * 1.25, lim.tx_bw_min), lim.tx_bw_max, max(fs, lim.tx_bw_min))
            self.bw.blockSignals(True)
            self.bw.setValue(auto / 1e6)
            self.bw.blockSignals(False)
        self.validate(issues)
        self._update_preview()
        notify = getattr(self.app, "tx_settings_changed", None)
        if notify is not None:
            notify()

    def validate(self, extra: list[L.Issue] | None = None) -> list[L.Issue]:
        lim = self.app.limits
        fs, bw, lo = self.fs.value() * 1e6, self.bw.value() * 1e6, self.lo.value() * 1e6
        issues = list(extra or [])
        issues += L.validate_rf("TX", lo, fs, bw, lim, streaming=False)
        issues += L.validate_tx_attenuation(self.att.value(), lim)
        issues += L.validate_shared_rate(fs, self.app.rx_running_fs() is not None,
                                         self.app.rx_running_fs(), "TX")
        kind = self.kind.currentText()
        if kind == "Data packets":
            issues += self.modem.validate(fs, bw, "TX")
            once = self.mode.currentIndex() == 1
            if once and fs > lim.usb_max_continuous:
                issues.append(L.Issue(L.ERROR, "Streamed (send once) TX needs a continuous USB "
                                               f"stream: keep fs <= {L.fmt_sps(lim.usb_max_continuous)}.",
                                      "fs", {"fs": lim.usb_max_continuous}))
            if self.waveform is not None and not once and len(self.waveform.iq) > lim.max_cyclic_samples:
                issues.append(L.Issue(L.ERROR, "Waveform too long for a cyclic buffer; use "
                                               "'Send once'.", "mode"))
        elif self.waveform is not None:
            if kind in ("CW tone", "Two-tone"):
                req = ([self.tone_f.value()] if kind == "CW tone"
                       else [self.tt_f1.value(), self.tt_f2.value()])
                issues += L.validate_baseband_tone([f * 1e3 for f in req], fs, bw)
                for f_req, f_act in zip(req, self.waveform.actual_freqs):
                    if abs(f_req * 1e3 - f_act) > 0.5:
                        issues.append(L.Issue(
                            L.INFO, f"Tone moved from {L.fmt_hz(f_req * 1e3)} to "
                                    f"{L.fmt_hz(f_act)} so the cyclic buffer holds an integer "
                                    "number of cycles (no phase jump / spurs at the wrap).",
                            "tone"))
            else:
                issues += L.validate_occupied_bw(self.waveform.occupied_bw, fs, bw, "TX", kind)
        if self.waveform is not None:
            peak = self.level.value()
            issues += L.validate_digital_level(peak, self.waveform.papr_db)
        self.issues = issues
        self.issues_view.set_issues(issues)
        tx_on = self.app.radio is not None and self.app.radio.tx_active
        self.start_btn.setEnabled(self.app.radio is not None and not tx_on
                                  and not L.has_errors(issues) and self.waveform is not None)
        return issues

    def _update_preview(self) -> None:
        w = self.waveform
        fs = self.fs.value() * 1e6
        bw = self.bw.value() * 1e6
        for line, x in zip(self.nyq_lines, (-fs / 2, fs / 2)):
            line.setValue(x)
        self.bw_region.setRegion((-bw / 2, bw / 2))
        if w is None:
            self.spec_curve.setData([], [])
            for c in (self.ti, self.tq, self.te):
                c.setData([], [])
            for lbl in (self.i_occ, self.i_papr, self.i_buf, self.i_pwr):
                lbl.setText("-")
            return
        scale = 10 ** (self.level.value() / 20)
        x = w.iq * scale
        nfft = 4096
        p = sp.power_spectrum_db(x, nfft, "Blackman-Harris", max_segments=64)
        f = (np.arange(nfft) - nfft // 2) * fs / nfft
        self.spec_curve.setData(f, p)
        self.spec_plot.setXRange(-fs * 0.6, fs * 0.6, padding=0)
        n = min(len(x), 4000)
        t = np.arange(n) / fs
        self.ti.setData(t, x.real[:n])
        self.tq.setData(t, x.imag[:n])
        self.te.setData(t, np.abs(x[:n]))
        rms = 10 * np.log10(np.mean(np.abs(x) ** 2) + 1e-20)
        self.i_occ.setText(L.fmt_hz(w.occupied_bw))
        self.i_papr.setText(f"{w.papr_db:.1f} dB / {rms:.1f} dBFS")
        self.i_buf.setText(f"{len(x)} samples = {len(x) / fs * 1e3:.2f} ms   {w.description}")
        est = APPROX_FULL_SCALE_DBM + self.att.value() + rms
        self.i_pwr.setText(f"≈ {est:.1f} dBm average (rough, uncalibrated)")

    def apply_fixes(self, fixes: dict) -> None:
        if "fs" in fixes and fixes["fs"]:
            self.fs.setValue(fixes["fs"] / 1e6)
        if "bw" in fixes and fixes["bw"]:
            self.bw_auto.setChecked(False)
            self.bw.setValue(fixes["bw"] / 1e6)
        if "lo" in fixes:
            self.lo.setValue(fixes["lo"] / 1e6)
        if "att" in fixes:
            self.att.setValue(fixes["att"])
        if "level" in fixes:
            self.level.setValue(fixes["level"])
        self.modem.apply_fixes(fixes)

    @staticmethod
    def _mod_name(p) -> str:
        return f"OFDM-{p.ofdm_nfft} {p.ofdm_mod}" if p.is_ofdm else p.modulation

    # ---------------------------------------------------------------- run
    def start(self) -> None:
        radio = self.app.radio
        if radio is None:
            return
        if self._regen.isActive() or self.waveform is None:
            self._regen.stop()                   # a change is pending: never send a stale
            self.regenerate()                    # waveform, build the current one now
        if self.waveform is None:
            return
        if L.has_errors(self.validate()):
            return
        lo, fs, bw = self.lo.value() * 1e6, self.fs.value() * 1e6, self.bw.value() * 1e6
        iq = (self.waveform.iq * 10 ** (self.level.value() / 20)).astype(np.complex64)
        cyclic = not (self.kind.currentText() == "Data packets" and self.mode.currentIndex() == 1)
        try:
            radio.configure_tx(lo, fs, bw, self.att.value())
            if cyclic:
                radio.tx_start(sig.ensure_min_length(iq), cyclic=True)
            else:
                radio.tx_start(None, cyclic=False)
                self.worker = TxStreamWorker(radio, iq)
                self.worker.progress.connect(lambda v: self.status.setText(
                    f"TX streaming at {L.fmt_hz(lo)}: {v:.0%}"))
                self.worker.error.connect(self._error)
                self.worker.done.connect(self.stop)
                self.worker.start()
        except (DeviceError, Exception) as exc:
            self._error(f"Could not start TX: {exc}")
            try:
                radio.tx_stop()
            except Exception:
                pass
            return
        self._set_running(True)
        self.status.setText(f"<b style='color:#ff6b6b'>TX ON</b> at {L.fmt_hz(lo)}, "
                            f"{L.fmt_sps(fs)}, attenuation {self.att.value():.2f} dB"
                            + ("" if cyclic else " (streaming once)"))
        self.app.tx_state_changed.emit()

    def stop(self) -> None:
        if self.worker is not None:
            self.worker.stop()
            self.worker = None
        radio = self.app.radio
        if radio is not None:
            try:
                radio.tx_stop()
            except Exception as exc:
                self._error(f"TX stop: {exc}")
        self._set_running(False)
        self.status.setText("TX idle (attenuation set to -89.75 dB, TX LO powered down)")
        self.validate()
        self.app.tx_state_changed.emit()

    def _error(self, msg: str) -> None:
        self.status.setText(f"<span style='color:#ff6b6b'>{msg}</span>")
        QMessageBox.warning(self, "Transmit", msg)

    def tx_settings(self) -> dict:
        return {"lo": self.lo.value() * 1e6, "fs": self.fs.value() * 1e6,
                "modem": self.modem.params()}

    def shutdown(self) -> None:
        if self.stop_btn.isEnabled():
            self.stop()


def _fmt_bytes(n: int) -> str:
    if n < 1024:
        return f"{n} B"
    if n < 1024 ** 2:
        return f"{n / 1024:.1f} kB"
    return f"{n / 1024 ** 2:.2f} MB"
