from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Iterable

import pandas as pd


def ensure_parent(path: str | Path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)


class JsonlWriter:
    def __init__(self, path: str | Path, overwrite: bool = False, flush_every: int = 1) -> None:
        self.path = Path(path)
        ensure_parent(self.path)
        if self.path.exists() and not overwrite:
            raise FileExistsError(f"Output exists: {self.path}. Pass overwrite=True or --overwrite.")
        self.f = open(self.path, "w", encoding="utf-8")
        self.flush_every = max(1, int(flush_every))
        self.n = 0

    def write(self, record: dict[str, Any]) -> None:
        self.f.write(json.dumps(record, ensure_ascii=False) + "\n")
        self.n += 1
        if self.n % self.flush_every == 0:
            self.f.flush()

    def close(self) -> None:
        self.f.flush()
        self.f.close()

    def __enter__(self) -> "JsonlWriter":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()


def read_jsonl(path: str | Path) -> pd.DataFrame:
    return pd.read_json(path, lines=True)


def infer_task_name(path: str | Path) -> str:
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rec = json.loads(line)
                return str(rec.get("task_name", "reversal"))
    return "reversal"


def write_json(path: str | Path, obj: Any) -> None:
    ensure_parent(path)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)


def write_records_jsonl(path: str | Path, records: Iterable[dict[str, Any]], overwrite: bool = True) -> None:
    with JsonlWriter(path, overwrite=overwrite) as writer:
        for rec in records:
            writer.write(rec)
