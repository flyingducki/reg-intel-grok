"""Allow ``python -m reg_intel_grok``."""

import sys

from .cli import main

if __name__ == "__main__":
    sys.exit(main())
