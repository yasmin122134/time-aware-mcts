"""Launch the compact graphical play screen."""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from time_aware_mcts.graphics.nice_ui import main


if __name__ == "__main__":
    # config_path = Path(__file__).resolve().parent / "configs" / "no_special_no_idle.json"
    config_path = Path(__file__).resolve().parent / "configs" / "small_grid2.json"
    main(config_path)
