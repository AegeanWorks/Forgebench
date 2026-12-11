"""Append-only attempt ledger and global alpha budget (R2)."""
import json
import time
from pathlib import Path


class Ledger:
    def __init__(self, path):
        self.path = Path(path)

    def append(self, record):
        record = dict(record)
        record.setdefault("ts", time.time())
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(record, sort_keys=True) + "\n")

    def records(self):
        if not self.path.exists():
            return []
        out = []
        for line in self.path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line:
                out.append(json.loads(line))
        return out

    def attempts_for(self, class_key):
        """K for the alpha budget: every recorded verdict on parent+class."""
        return sum(1 for r in self.records()
                   if r.get("class_key") == class_key and r.get("phase") == "verdict")

    def alpha_for(self, class_key):
        return 0.05 / max(1, self.attempts_for(class_key))