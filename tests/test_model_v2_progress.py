import json
import multiprocessing
from concurrent.futures import ProcessPoolExecutor

from reversal_llm.model_v2.progress import DirectProgressQueue, RunProgress, cell_restart_total


def _spawn_progress_event(progress_queue, cell_index):
    progress_queue.put({"cell_index": cell_index, "advance": 1})
    return cell_index


def test_primary_cell_progress_total_counts_every_optimizer_restart():
    assert cell_restart_total(k_count=6, inner_starts=20, outer_starts=50) == 5300


def test_progress_snapshot_tracks_stage_restart_and_completion(tmp_path):
    display = RunProgress(
        cells=[("hosted/model-a", "cot")],
        total_per_cell=2,
        output_directory=tmp_path,
        show_bars=False,
        snapshot_interval_seconds=0.0,
    )
    sink = DirectProgressQueue(display)
    sink.put(
        {
            "cell_index": 0,
            "advance": 1,
            "outer": 2,
            "candidate": "full",
            "k": 3,
            "phase": "inner",
            "inner": 1,
            "restart_index": 0,
            "n_starts": 2,
            "status": "valid",
        }
    )
    snapshot = json.loads((tmp_path / "progress.json").read_text())
    assert snapshot["cells"][0]["completed_starts"] == 1
    assert snapshot["cells"][0]["current"]["outer"] == 2
    display.complete_cell(0)
    display.close()
    snapshot = json.loads((tmp_path / "progress.json").read_text())
    assert snapshot["cells"][0]["status"] == "complete"
    assert snapshot["cells"][0]["fraction"] == 1.0


def test_spawn_workers_can_report_through_parent_owned_manager_queue():
    context = multiprocessing.get_context("spawn")
    with context.Manager() as manager:
        progress_queue = manager.Queue()
        with ProcessPoolExecutor(max_workers=2, mp_context=context) as executor:
            futures = [
                executor.submit(_spawn_progress_event, progress_queue, cell_index)
                for cell_index in range(2)
            ]
            assert sorted(future.result() for future in futures) == [0, 1]
        events = sorted(progress_queue.get(timeout=2)["cell_index"] for _ in range(2))
    assert events == [0, 1]
