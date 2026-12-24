"""``python -m ember_sim`` is the same as ``ember``, for shells that do not find the command."""

import sys

from .cli import main

sys.exit(main())
