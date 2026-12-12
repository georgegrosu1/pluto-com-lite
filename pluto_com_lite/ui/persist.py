"""Remember the user's settings between sessions (QSettings).

Each tab lists the attributes to keep in `PERSIST`, in restore order (the order in which the
values depend on each other, e.g. the sample rate before the symbol rate). Supported: spin boxes,
combo boxes (by text), check boxes and radio buttons, line and plain text edits, FolderRow,
ModemParamsWidget (as its ModemParams). The channel simulator, the window geometry, the current
tab and every tab's splitters are kept too.

What is deliberately not kept: TX on/off, recording, the loopback mode and the XO correction
(they belong to one session or to one device), and the 3D view (needs OpenGL at start-up).

Settings are stored per user (the registry on Windows). The environment variable
PLUTO_COM_SETTINGS can point to an INI file instead (used by the tests).
"""

from __future__ import annotations

import dataclasses
import json
import os

from PySide6.QtCore import QByteArray, QSettings
from PySide6.QtWidgets import (QAbstractButton, QComboBox, QDoubleSpinBox, QLineEdit,
                               QPlainTextEdit, QRadioButton, QSpinBox, QSplitter, QWidget)

from ..dsp.fading import ChannelConfig
from ..dsp.modem import ModemParams

ORG = APP = "pluto-com-lite"
VERSION = 1          # bump to drop settings saved by an incompatible layout


def store() -> QSettings:
    path = os.environ.get("PLUTO_COM_SETTINGS")
    if path:
        return QSettings(path, QSettings.IniFormat)
    return QSettings(ORG, APP)


# --------------------------------------------------------------------------- widgets
def get_value(w):
    from .common import FolderRow, ModemParamsWidget
    if isinstance(w, ModemParamsWidget):
        return json.dumps(dataclasses.asdict(w.params()))
    if isinstance(w, FolderRow):
        return w.edit.text()
    if isinstance(w, (QDoubleSpinBox, QSpinBox)):
        return w.value()
    if isinstance(w, QComboBox):
        return w.currentText()
    if isinstance(w, QAbstractButton):
        return bool(w.isChecked())
    if isinstance(w, QLineEdit):
        return w.text()
    if isinstance(w, QPlainTextEdit):
        return w.toPlainText()
    raise TypeError(f"cannot persist {type(w).__name__}")


def set_value(w, v) -> None:
    from .common import FolderRow, ModemParamsWidget
    if isinstance(w, ModemParamsWidget):
        fields = {f.name for f in dataclasses.fields(ModemParams)}
        d = {k: val for k, val in json.loads(v).items() if k in fields}
        w.set_params(ModemParams(**d))
    elif isinstance(w, FolderRow):
        w.edit.setText(str(v))
    elif isinstance(w, QDoubleSpinBox):
        w.setValue(float(v))
    elif isinstance(w, QSpinBox):
        w.setValue(int(float(v)))
    elif isinstance(w, QComboBox):
        i = w.findText(str(v))
        if i >= 0:
            w.setCurrentIndex(i)
    elif isinstance(w, QRadioButton):
        if _bool(v):                     # the checked one of the group
            w.setChecked(True)
    elif isinstance(w, QAbstractButton):
        w.setChecked(_bool(v))
    elif isinstance(w, QLineEdit):
        w.setText(str(v))
    elif isinstance(w, QPlainTextEdit):
        w.setPlainText(str(v))
    else:
        raise TypeError(f"cannot restore {type(w).__name__}")


def _bool(v) -> bool:
    return v if isinstance(v, bool) else str(v).lower() in ("true", "1")


def save_tab(qs: QSettings, group: str, tab: QWidget) -> None:
    qs.beginGroup(group)
    for name in getattr(tab, "PERSIST", ()):
        qs.setValue(name, get_value(getattr(tab, name)))
    qs.setValue("_splitters", [s.saveState() for s in _splitters(tab)])
    qs.endGroup()


def load_tab(qs: QSettings, group: str, tab: QWidget) -> None:
    qs.beginGroup(group)
    for name in getattr(tab, "PERSIST", ()):
        if not qs.contains(name):
            continue
        v = qs.value(name)
        skip = getattr(tab, "persist_skip", None)
        if skip is not None and skip(name, v):
            continue
        try:
            set_value(getattr(tab, name), v)
        except (TypeError, ValueError, json.JSONDecodeError):
            pass                         # a stale or hand-edited value: keep the default
    states = qs.value("_splitters") or []
    splitters = _splitters(tab)
    if isinstance(states, list) and len(states) == len(splitters):
        for s, st in zip(splitters, states):
            if isinstance(st, QByteArray):
                s.restoreState(st)
    qs.endGroup()


def _splitters(tab: QWidget) -> list[QSplitter]:
    return tab.findChildren(QSplitter)


# --------------------------------------------------------------------------- channel
def channel_to_json(cfg: ChannelConfig) -> str:
    return json.dumps(dataclasses.asdict(cfg))


def channel_from_json(s: str) -> ChannelConfig:
    fields = {f.name: f for f in dataclasses.fields(ChannelConfig)}
    d = {}
    for k, v in json.loads(s).items():
        if k in fields:
            d[k] = tuple(v) if isinstance(v, list) else v
    return ChannelConfig(**d)
