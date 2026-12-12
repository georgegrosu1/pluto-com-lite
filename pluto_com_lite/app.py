"""Application entry point."""

from __future__ import annotations

import argparse
import sys


def _dark_palette(app) -> None:
    from PySide6.QtGui import QColor, QPalette
    app.setStyle("Fusion")
    p = QPalette()
    base, alt, text = QColor("#1b1e24"), QColor("#23272f"), QColor("#d7dae0")
    p.setColor(QPalette.Window, base)
    p.setColor(QPalette.WindowText, text)
    p.setColor(QPalette.Base, QColor("#15171c"))
    p.setColor(QPalette.AlternateBase, alt)
    p.setColor(QPalette.ToolTipBase, alt)
    p.setColor(QPalette.ToolTipText, text)
    p.setColor(QPalette.Text, text)
    p.setColor(QPalette.Button, alt)
    p.setColor(QPalette.ButtonText, text)
    p.setColor(QPalette.Highlight, QColor("#2f6fb3"))
    p.setColor(QPalette.HighlightedText, QColor("#ffffff"))
    p.setColor(QPalette.Disabled, QPalette.Text, QColor("#666b75"))
    p.setColor(QPalette.Disabled, QPalette.ButtonText, QColor("#666b75"))
    p.setColor(QPalette.Disabled, QPalette.WindowText, QColor("#666b75"))
    app.setPalette(p)
    app.setStyleSheet("QGroupBox { font-weight: bold; border: 1px solid #2f3542; "
                      "border-radius: 6px; margin-top: 10px; padding-top: 6px; } "
                      "QGroupBox::title { subcontrol-origin: margin; left: 8px; } "
                      "QGroupBox * { font-weight: normal; }")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="ADALM-PLUTO transceiver & spectrum analyzer")
    parser.add_argument("--uri", help="device URI, e.g. usb:, ip:192.168.2.1 or sim:")
    parser.add_argument("--sim", action="store_true", help="start with the simulator")
    parser.add_argument("--reset-settings", action="store_true",
                        help="forget the saved settings and start with the defaults")
    args = parser.parse_args(argv)

    from .iio_loader import ensure_libiio
    ensure_libiio()          # must happen before pyqtgraph/adi pull in `iio`

    from PySide6.QtWidgets import QApplication

    from .ui.main_window import MainWindow

    app = QApplication.instance() or QApplication(sys.argv)
    _dark_palette(app)
    if args.reset_settings:
        from .ui import persist
        persist.store().clear()
    win = MainWindow(initial_uri="sim:" if args.sim else args.uri)
    win.show()
    return app.exec()


if __name__ == "__main__":
    sys.exit(main())
