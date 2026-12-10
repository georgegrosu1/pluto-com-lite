"""Start pluto-com-lite:  python run.py  [--sim | --uri usb:|ip:192.168.2.1]"""

import sys

from pluto_com_lite.app import main

if __name__ == "__main__":
    sys.exit(main())
