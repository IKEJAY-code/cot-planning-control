from __future__ import annotations

import argparse
import json
import time

import jax
import numpy as np
from scipy.optimize import minimize

from reversal_llm.model_v2.config import FrozenConfig
from reversal_llm.model_v2.fit import _objective_functions
from reversal_llm.model_v2.parameters import ParameterLayout
from reversal_llm.model_v2.validation import generate_frozen_synthetic


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark one frozen recovery objective")
    parser.add_argument("--frozen-config", default="configs/model_v2_frozen.yaml")
    parser.add_argument("--k", type=int, default=3, choices=range(1, 7))
    parser.add_argument("--signal", default="strong", choices=("moderate", "strong"))
    parser.add_argument("--replicate", type=int, default=0)
    parser.add_argument("--maxiter", type=int, default=100)
    args = parser.parse_args()

    frozen = FrozenConfig.load(args.frozen_config)
    started = time.monotonic()
    simulated = generate_frozen_synthetic(
        frozen, k=args.k, signal=args.signal, replicate=args.replicate
    )
    generation_seconds = time.monotonic() - started
    layout = ParameterLayout.create(args.k, "full")
    initial = layout.neutral_vector()
    started = time.monotonic()
    evaluate = _objective_functions(layout, simulated.dataset)
    compile_seconds = time.monotonic() - started
    started = time.monotonic()
    result = minimize(
        evaluate,
        initial,
        jac=True,
        method="L-BFGS-B",
        options={"maxiter": args.maxiter, "ftol": 1e-12, "gtol": 1e-6, "maxls": 50},
    )
    optimization_seconds = time.monotonic() - started
    objective, gradient = evaluate(np.asarray(result.x, dtype=np.float64))
    print(
        json.dumps(
            {
                "backend": jax.default_backend(),
                "devices": [str(device) for device in jax.devices()],
                "k": args.k,
                "signal": args.signal,
                "replicate": args.replicate,
                "maxiter": args.maxiter,
                "generation_seconds": generation_seconds,
                "compile_seconds": compile_seconds,
                "optimization_seconds": optimization_seconds,
                "objective": float(objective),
                "iterations": int(result.nit),
                "function_evaluations": int(result.nfev),
                "optimizer_success": bool(result.success),
                "gradient_infinity_norm": float(np.max(np.abs(gradient))),
            },
            indent=2,
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
