"""Bounded CSV checkpoints for one sensitivity worker's derived tables.

The context manager flushes on normal exit and Python exceptions (including
KeyboardInterrupt). SIGKILL/power loss can lose the unflushed tail; successful
per-scenario run artifacts remain the resume authority.
"""
from __future__ import annotations

import csv
import os
from pathlib import Path
import tempfile

import pandas as pd


class CsvRowBuffer:
    def __init__(self, flush_every: int = 10):
        if isinstance(flush_every, bool) or int(flush_every) != flush_every or flush_every < 1:
            raise ValueError("flush_every must be a positive integer")
        self.flush_every = int(flush_every)
        self._rows: dict[Path, list[dict]] = {}

    def append(self, rows, path: Path) -> int:
        rows = [dict(row) for row in rows]
        if not rows:
            return 0
        path = Path(path)
        self._rows.setdefault(path, []).extend(rows)
        if len(self._rows[path]) >= self.flush_every:
            self._flush_path(path)
        return len(rows)

    def _flush_path(self, path: Path) -> None:
        rows = self._rows.get(path, [])
        if not rows:
            return
        path.parent.mkdir(parents=True, exist_ok=True)
        frame = pd.DataFrame(rows)
        has_header = path.exists() and path.stat().st_size > 0
        if has_header:
            with path.open(encoding="utf-8-sig", newline="") as stream:
                columns = next(csv.reader(stream))
            extra = [column for column in frame if column not in columns]
            if extra:
                # Parameter keys may grow across samples; keep earlier rows
                # aligned rather than appending values under the wrong header.
                previous = pd.read_csv(path, dtype=str, keep_default_na=False)
                combined = pd.concat([previous, frame], ignore_index=True, sort=False)
                fd, temporary = tempfile.mkstemp(prefix=path.name + ".", suffix=".tmp", dir=path.parent)
                try:
                    with os.fdopen(fd, "w", encoding="utf-8-sig", newline="") as stream:
                        combined.to_csv(stream, index=False)
                    os.replace(temporary, path)
                finally:
                    if os.path.exists(temporary):
                        os.unlink(temporary)
                rows.clear()
                return
            frame = frame.reindex(columns=columns)
        payload = frame.to_csv(index=False, header=not has_header).encode(
            "utf-8" if has_header else "utf-8-sig"
        )
        # Roll back a short/failed write so retrying flush cannot duplicate rows.
        with path.open("a+b") as stream:
            stream.seek(0, os.SEEK_END)
            original_size = stream.tell()
            try:
                stream.write(payload)
                stream.flush()
            except BaseException:
                stream.truncate(original_size)
                raise
        rows.clear()

    def flush(self) -> None:
        for path in self._rows:
            self._flush_path(path)

    def __enter__(self):
        return self

    def __exit__(self, *exception):
        self.flush()
        return False
