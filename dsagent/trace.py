"""JSONL run traces: one line per event, appended as the run happens.

Written incrementally rather than at the end so that a run killed halfway
still leaves everything it had done. The same file is the input to
`ReplayClient`, which is why each step records the tool and arguments
verbatim.
"""

from __future__ import annotations

import json
import threading
import time
from pathlib import Path
from typing import Any


class TraceWriter:
    def __init__(self, path: str | Path | None) -> None:
        self.path = Path(path) if path else None
        # The eval runs examples on a thread pool, so appends are serialised
        # here; without this, two runs' lines interleave mid-line and the
        # trace stops being parseable — and therefore stops being replayable.
        self._lock = threading.Lock()
        if self.path is not None:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            # Truncate: a trace file describes exactly one eval run, and an
            # appended-to trace would replay two runs interleaved.
            self.path.write_text("", encoding="utf-8")

    def emit(self, event: str, **fields: Any) -> None:
        if self.path is None:
            return
        record = {"ts": round(time.time(), 3), "event": event, **fields}
        line = json.dumps(record, ensure_ascii=False, default=str) + "\n"
        with self._lock, open(self.path, "a", encoding="utf-8") as handle:
            handle.write(line)
