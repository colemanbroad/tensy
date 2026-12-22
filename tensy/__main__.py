"""Entry point for `python3 -m tensy`."""

import sys
from .cli import main

raise SystemExit(main(sys.argv[1:]))
