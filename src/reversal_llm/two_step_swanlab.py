from __future__ import annotations

import os
import threading
from collections import deque
from typing import Any

_init_lock = threading.Lock()
_global_run = None


def _get_or_create_run(sl_cfg: Any, run_config: dict[str, Any]):
    """Return the process-level SwanLab run, creating it on first call."""
    global _global_run
    if _global_run is not None:
        return _global_run

    import swanlab

    with _init_lock:
        if _global_run is not None:          # re-check under lock
            return _global_run

        api_key = sl_cfg.api_key or os.environ.get("SWANLAB_API_KEY")
        if api_key:
            swanlab.login(api_key=api_key, save=False)

        prefix = sl_cfg.experiment_prefix or ""
        experiment_name = f"{prefix}experiment"

        kwargs: dict[str, Any] = dict(
            project=sl_cfg.project,
            experiment_name=experiment_name,
            config=run_config,
            mode="cloud",
            logdir=None,
        )
        if sl_cfg.workspace:
            kwargs["workspace"] = sl_cfg.workspace

        _global_run = swanlab.init(**kwargs)

    return _global_run


class SwanLabSessionLogger:
    """
    Per-session logger that writes to a shared SwanLab run.

    Each session's metrics are namespaced as:
      {condition}_s{session_id}/step1/choice_lum
      {condition}_s{session_id}/reward/trial
      ...

    This allows all sessions to coexist in a single run while
    remaining visually separable in the SwanLab UI.
    """

    def __init__(
        self,
        run: Any,
        condition: str,
        session_id: int,
        optimal_second: dict[str, str] | None = None,
    ):
        self._run = run
        self._prefix = f"{condition}_s{session_id}"
        self._optimal_second = optimal_second or {"RED": "DAX", "BLUE": "ZIG"}
        self._prev_step1: str | None = None
        self._lum_buf:  deque[int] = deque(maxlen=20)
        self._stay_buf: deque[int] = deque(maxlen=20)
        self._opt2_buf: deque[int] = deque(maxlen=20)
        self._cumulative = 0

    def log_trial(
        self,
        round_idx: int,
        phase: str,
        first_choice: str,
        state: str,
        second_choice: str,
        reward: int,
        total_points: int,
        reward_probs: dict[str, float] | None = None,
    ) -> None:
        p = self._prefix
        metrics: dict[str, Any] = {}

        # Stage 1
        is_lum = int(first_choice == "LUM")
        self._lum_buf.append(is_lum)
        metrics[f"{p}/step1/choice_lum"]   = is_lum
        metrics[f"{p}/step1/lum_rate_20"]  = sum(self._lum_buf) / len(self._lum_buf)

        if self._prev_step1 is not None:
            stay = int(first_choice == self._prev_step1)
            self._stay_buf.append(stay)
            metrics[f"{p}/step1/stay"]         = stay
            metrics[f"{p}/step1/stay_rate_20"] = sum(self._stay_buf) / len(self._stay_buf)
        self._prev_step1 = first_choice

        # Stage 2
        optimal_a2 = self._optimal_second.get(state)
        is_opt = int(second_choice == optimal_a2) if optimal_a2 else 0
        self._opt2_buf.append(is_opt)
        metrics[f"{p}/step2/state_is_blue"]    = int(state == "BLUE")
        metrics[f"{p}/step2/choice_optimal"]   = is_opt
        metrics[f"{p}/step2/optimal_rate_20"]  = sum(self._opt2_buf) / len(self._opt2_buf)

        # Reward
        self._cumulative += reward
        metrics[f"{p}/reward/trial"]      = reward
        metrics[f"{p}/reward/cumulative"] = self._cumulative

        # Drift
        if reward_probs:
            for action, prob in reward_probs.items():
                metrics[f"{p}/drift/prob_{action}"] = prob

        self._run.log(metrics, step=round_idx)

    def finish(self) -> None:
        # The shared run is kept alive for other sessions; do not close it here.
        pass


class _NullLogger:
    def log_trial(self, *args: Any, **kwargs: Any) -> None:
        pass

    def finish(self) -> None:
        pass


def make_session_logger(
    sl_cfg: Any,
    condition: str,
    session_id: int,
    run_config: dict[str, Any],
    optimal_second: dict[str, str] | None = None,
) -> SwanLabSessionLogger | _NullLogger:
    if not sl_cfg.enabled:
        return _NullLogger()

    try:
        run = _get_or_create_run(sl_cfg, run_config)
        return SwanLabSessionLogger(
            run=run,
            condition=condition,
            session_id=session_id,
            optimal_second=optimal_second,
        )
    except Exception as exc:
        import warnings
        warnings.warn(f"SwanLab init failed for session {session_id}: {exc}")
        return _NullLogger()
