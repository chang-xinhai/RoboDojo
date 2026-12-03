"""Run the recorded cloth configuration on an explicit input in its prepared release environment."""
import os
from pathlib import Path

from scripts.roboarc_lite.replay import execute, options


if __name__ == "__main__":
    raise SystemExit(execute(options(), Path(os.environ["ROBOARC_CHECKOUT"])))
