#!/usr/bin/env python3
"""Launch the IMU + video annotation web UI."""

import json
import sys
import time
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[2]
_LOG_PATH = _ROOT / ".cursor" / "debug-52f9b5.log"

# #region agent log
def _dbg(hypothesis_id: str, location: str, message: str, data: dict, run_id: str = "startup") -> None:
    entry = {
        "sessionId": "52f9b5",
        "hypothesisId": hypothesis_id,
        "location": location,
        "message": message,
        "data": data,
        "timestamp": int(time.time() * 1000),
        "runId": run_id,
    }
    try:
        with _LOG_PATH.open("a", encoding="utf-8") as f:
            f.write(json.dumps(entry) + "\n")
    except OSError:
        pass


_dbg(
    "H1",
    "app.py:pre-import",
    "launcher sys.path before import",
    {"root": str(_ROOT), "root_on_path": str(_ROOT) in sys.path, "argv": sys.argv},
)
# #endregion

if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from dataset.annotate.server import main

# #region agent log
_dbg("H1", "app.py:post-import", "server import ok", {"main_module": main.__module__}, run_id="post-fix")
# #endregion

if __name__ == "__main__":
    main()
