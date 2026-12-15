"""Parent-owned progress display and persistent progress snapshots."""

from __future__ import annotations

import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from tqdm.auto import tqdm


def cell_restart_total(*, k_count: int, inner_starts: int, outer_starts: int) -> int:
    """Exact number of optimizer starts in one five-outer, two-candidate cell."""

    return 5 * 2 * (4 * k_count * inner_starts + outer_starts)


class RunProgress:
    """Render one stable bar per cell and maintain an inspectable JSON snapshot."""

    def __init__(
        self,
        *,
        cells: list[tuple[str, str]],
        total_per_cell: int,
        output_directory: str | Path,
        show_bars: bool | None = None,
        snapshot_interval_seconds: float = 1.0,
    ) -> None:
        self.cells = cells
        self.total_per_cell = int(total_per_cell)
        self.completed = [0 for _ in cells]
        self.status = ["queued" for _ in cells]
        self.current: list[dict[str, Any] | None] = [None for _ in cells]
        self.snapshot_path = Path(output_directory) / "progress.json"
        self.snapshot_interval_seconds = float(snapshot_interval_seconds)
        self._last_snapshot = 0.0
        disable = not sys.stderr.isatty() if show_bars is None else not show_bars
        self.bars = [
            tqdm(
                total=self.total_per_cell,
                desc=f"{model.rsplit('/', 1)[-1]} {condition}",
                position=index,
                leave=True,
                unit="rst",
                dynamic_ncols=True,
                disable=disable,
                bar_format=(
                    "{desc:<24.24} {percentage:3.0f}%|{bar:12}| "
                    "{n_fmt}/{total_fmt} ETA {remaining} {postfix}"
                ),
            )
            for index, (model, condition) in enumerate(cells)
        ]
        self._write_snapshot(force=True)

    @staticmethod
    def _detail(event: dict[str, Any]) -> str:
        phase = str(event.get("phase", "fit"))
        if phase == "data":
            return str(event.get("status", "loading data"))
        location = f"O{event.get('outer')} {event.get('candidate')} K{event.get('k')}"
        if phase == "inner":
            location += f" I{event.get('inner')}"
        else:
            location += " REFIT"
        restart = event.get("restart_index")
        if restart is not None:
            location += f" R{int(restart) + 1}/{event.get('n_starts')}"
        return f"{location} {event.get('status', phase)}"

    def update(self, event: dict[str, Any]) -> None:
        cell_index = int(event["cell_index"])
        if self.status[cell_index] == "complete":
            return
        advance = int(event.get("advance", 0))
        self.completed[cell_index] = min(
            self.total_per_cell, self.completed[cell_index] + advance
        )
        self.status[cell_index] = "running"
        self.current[cell_index] = dict(event)
        bar = self.bars[cell_index]
        bar.set_postfix_str(self._detail(event), refresh=advance == 0)
        if advance:
            bar.update(advance)
        self._write_snapshot()

    def complete_cell(self, cell_index: int) -> None:
        self.status[cell_index] = "complete"
        self.completed[cell_index] = self.total_per_cell
        bar = self.bars[cell_index]
        if bar.n < self.total_per_cell:
            bar.update(self.total_per_cell - bar.n)
        bar.set_postfix_str("complete", refresh=True)
        self._write_snapshot(force=True)

    def fail_cell(self, cell_index: int, message: str) -> None:
        self.status[cell_index] = "failed"
        self.current[cell_index] = {"error": message}
        self.bars[cell_index].set_postfix_str("FAILED", refresh=True)
        self._write_snapshot(force=True)

    def _write_snapshot(self, *, force: bool = False) -> None:
        now = time.monotonic()
        if not force and now - self._last_snapshot < self.snapshot_interval_seconds:
            return
        rows = []
        for index, (model, condition) in enumerate(self.cells):
            completed = self.completed[index]
            rows.append(
                {
                    "cell_index": index,
                    "model": model,
                    "condition": condition,
                    "status": self.status[index],
                    "completed_starts": completed,
                    "total_starts": self.total_per_cell,
                    "fraction": completed / self.total_per_cell,
                    "current": self.current[index],
                }
            )
        payload = {
            "model_version": "model-v2",
            "progress_unit": "optimizer_restart",
            "updated_at_utc": datetime.now(timezone.utc).isoformat(),
            "cells": rows,
        }
        temporary = self.snapshot_path.with_suffix(".json.tmp")
        temporary.write_text(json.dumps(payload, indent=2, sort_keys=True))
        temporary.replace(self.snapshot_path)
        self._last_snapshot = now

    def close(self) -> None:
        self._write_snapshot(force=True)
        for bar in self.bars:
            bar.close()


class DirectProgressQueue:
    """Queue-compatible in-process sink used when workers=1."""

    def __init__(self, display: RunProgress) -> None:
        self.display = display

    def put(self, event: dict[str, Any]) -> None:
        self.display.update(event)
