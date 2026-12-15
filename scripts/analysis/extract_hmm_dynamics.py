#!/usr/bin/env python3
"""Extract per-trial MoA-HMM latent-mode dynamics and fold dwell statistics.

Streams ``nmi_model_and_probe_results.zip`` directly (without decompressing
16,152 files to disk) across all 4 language-model families x 2 conditions
(CoT / No-CoT) x 5 outer CV folds (= 40 folds, 100,000 held-out Stage-1 trials)
and deterministically reproduces:

  1. ``moa_hmm_fold_dwell_stats.csv`` (40 outer-fold dwell & switching summaries)
  2. ``moa_hmm_trial_dynamics_100k.csv.gz`` (100,000 OOF trials with Viterbi
     state, switch flags, total-variation posterior shift, normalized entropy,
     posterior-weighted controller weights, effective logit shares, and
     consecutive omission streaks)

Used by Figures 4 and 5 and the Methods section ("Latent-mode dynamics,
within-session drift and loss-streak switching").

Usage:
    python scripts/analysis/extract_hmm_dynamics.py \
        --zip data_local/nmi_model_and_probe_results.zip \
        --out-dir paper/cot_trace_examples
"""

from __future__ import annotations

import argparse
import io
import json
import zipfile
from pathlib import Path
from typing import List, Tuple

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]

M2_RUN_PREFIX = "nmi_model_and_probe_results/model-v2-runs/20260831_6_model-v2_01e2c45"

CELLS: List[Tuple[str, str, str]] = [
    ("Q3-14B", "qwen3_14b", "hosted_vllm_qwen3-14b"),
    ("G4-12B", "gemma4_12b", "hosted_vllm_gemma-4-12b-it"),
    ("GLM-4.7", "glm47_flash", "hosted_vllm_glm-4.7-flash"),
    ("Q3.5-35B", "qwen35_35b_a3b", "hosted_vllm_qwen3.5-35b-a3b"),
]


def extract_dynamics(zip_path: Path, out_dir: Path) -> None:
    """Stream frozen model-v2 outer refits and write trial + fold dynamics tables."""
    out_dir.mkdir(parents=True, exist_ok=True)

    dwell_rows = []
    trial_rows = []

    with zipfile.ZipFile(zip_path, "r") as zf:
        all_names = zf.namelist()

        for fam, mkey, cell_base in CELLS:
            for cond in ("cot", "nocot"):
                cell = f"{cell_base}__{cond}"
                for fold in range(5):
                    prefix = f"{M2_RUN_PREFIX}/cells/{cell}/outer_{fold}/full/"
                    fit_files = [
                        n
                        for n in all_names
                        if n.startswith(prefix) and n.endswith("/outer_refit/fit_summary.json")
                    ]
                    if not fit_files:
                        raise FileNotFoundError(f"Missing outer_refit fit_summary.json under {prefix}")
                    fit_path = fit_files[0]
                    k_dir = fit_path.rsplit("/fit_summary.json", 1)[0]
                    K = int(k_dir.split("/")[-2][1:])

                    fs = json.loads(zf.read(fit_path).decode("utf-8"))
                    cp = fs["constrained_parameters"]
                    A = np.array(cp["transition"], dtype=float)
                    diag = np.diag(A)
                    exp_dwell = 1.0 / np.maximum(1.0 - diag, 1e-6)
                    beta_mbr = np.array(cp["beta_mbr"], dtype=float)
                    beta_mfr = np.array(cp["beta_mfr"], dtype=float)
                    beta_mfc = np.array(cp["beta_mfc"], dtype=float)

                    diag_npz = np.load(
                        io.BytesIO(zf.read(f"{k_dir}/raw_state_diagnostics_test__not_paper_facing.npz"))
                    )
                    act_npz = np.load(io.BytesIO(zf.read(f"{k_dir}/activation_targets_test.npz")))

                    sess_idx = diag_npz["global_session_index"]
                    rounds = diag_npz["round"]
                    post = diag_npz["smoothed_state_probability"]
                    vit = diag_npz["viterbi_state"]
                    eff = act_npz["effective_contribution1"]
                    adv = act_npz["advice1_scaled"]
                    rew = act_npz["reward"]
                    a1 = act_npz["a1"]
                    s2 = act_npz["s2"]

                    ent = -(post * np.log(np.maximum(post, 1e-12))).sum(axis=-1) / np.log(max(K, 2))
                    switches = (vit[:, 1:] != vit[:, :-1]).mean(axis=1)

                    # Realized Viterbi contiguous dwell runs
                    run_lens = []
                    for si in range(vit.shape[0]):
                        seq = vit[si]
                        cur = 1
                        for t in range(1, len(seq)):
                            if seq[t] == seq[t - 1]:
                                cur += 1
                            else:
                                run_lens.append(cur)
                                cur = 1
                        run_lens.append(cur)

                    dwell_rows.append(
                        {
                            "fam": fam,
                            "cond": cond,
                            "fold": fold,
                            "K": K,
                            "mean_self_trans": float(diag.mean()),
                            "median_exp_dwell": float(np.median(exp_dwell)),
                            "mean_vit_switch_rate": float(switches.mean()),
                            "median_vit_runlen": float(np.median(run_lens)),
                            "mean_vit_runlen": float(np.mean(run_lens)),
                            "mean_norm_entropy": float(ent.mean()),
                        }
                    )

                    abs_eff = np.abs(eff)
                    tot_eff = abs_eff.sum(axis=-1) + 1e-12
                    sh = abs_eff / tot_eff[:, :, None]

                    sw_flag = np.zeros_like(vit, dtype=int)
                    sw_flag[:, 1:] = (vit[:, 1:] != vit[:, :-1]).astype(int)

                    # Total-variation distance between consecutive smoothed posteriors
                    post_shift = np.zeros((vit.shape[0], vit.shape[1]), dtype=float)
                    post_shift[:, 1:] = 0.5 * np.abs(post[:, 1:, :] - post[:, :-1, :]).sum(axis=-1)

                    post_beta_mbr = (post * beta_mbr[None, None, :]).sum(axis=-1)
                    post_abs_beta_mbr = (post * np.abs(beta_mbr)[None, None, :]).sum(axis=-1)
                    post_beta_mfr = (post * beta_mfr[None, None, :]).sum(axis=-1)
                    post_beta_mfc = (post * beta_mfc[None, None, :]).sum(axis=-1)

                    for si in range(vit.shape[0]):
                        s_id = int(sess_idx[si, 0])
                        loss_streak = 0
                        for ti in range(vit.shape[1]):
                            prev_rew = int(rew[si, ti - 1]) if ti > 0 else -1
                            if ti > 0:
                                loss_streak = (loss_streak + 1) if prev_rew == 0 else 0
                            trial_rows.append(
                                (
                                    fam,
                                    mkey,
                                    cond,
                                    fold,
                                    K,
                                    s_id,
                                    int(rounds[si, ti]),
                                    int(vit[si, ti]),
                                    int(sw_flag[si, ti]),
                                    float(post_shift[si, ti]),
                                    float(ent[si, ti]),
                                    float(post_beta_mbr[si, ti]),
                                    float(post_abs_beta_mbr[si, ti]),
                                    float(post_beta_mfr[si, ti]),
                                    float(post_beta_mfc[si, ti]),
                                    float(abs_eff[si, ti, 0]),
                                    float(abs_eff[si, ti, 1]),
                                    float(abs_eff[si, ti, 2]),
                                    float(abs_eff[si, ti, 3]),
                                    float(sh[si, ti, 0]),
                                    float(sh[si, ti, 1]),
                                    float(sh[si, ti, 2]),
                                    float(sh[si, ti, 3]),
                                    float(adv[si, ti, 0]),
                                    float(eff[si, ti, 0]),
                                    int(a1[si, ti]),
                                    int(s2[si, ti]),
                                    int(rew[si, ti]),
                                    prev_rew,
                                    loss_streak,
                                )
                            )

    ddf = pd.DataFrame(dwell_rows)
    ddf.to_csv(out_dir / "moa_hmm_fold_dwell_stats.csv", index=False)

    cols = [
        "fam",
        "mkey",
        "cond",
        "fold",
        "K",
        "sess",
        "round",
        "vit",
        "sw_flag",
        "post_shift",
        "norm_ent",
        "post_beta_mbr",
        "post_abs_beta_mbr",
        "post_beta_mfr",
        "post_beta_mfc",
        "abs_mbr",
        "abs_mfr",
        "abs_mbc",
        "abs_mfc",
        "sh_mbr",
        "sh_mfr",
        "sh_mbc",
        "sh_mfc",
        "adv_mbr",
        "eff_mbr",
        "a1",
        "s2",
        "rew",
        "prev_rew",
        "loss_streak",
    ]
    tdf = pd.DataFrame(trial_rows, columns=cols)
    tdf.to_csv(out_dir / "moa_hmm_trial_dynamics_100k.csv.gz", index=False, compression="gzip")

    print(f"[extract_hmm_dynamics] Saved {len(ddf)} folds and {len(tdf):,} OOF trials to {out_dir}")
    print("\n=== Fold Dwell Summary (by family x condition) ===")
    print(
        ddf.groupby(["fam", "cond"])[
            ["K", "mean_self_trans", "mean_vit_switch_rate", "mean_vit_runlen", "mean_norm_entropy"]
        ]
        .mean()
        .round(3)
        .to_string()
    )
    print("\n=== Loss-Streak Switching Summary (round >= 5, CoT) ===")
    cot = tdf[(tdf["cond"] == "cot") & (tdf["round"] >= 5)].copy()
    cot["ls_bin"] = cot["loss_streak"].clip(upper=4)
    print(cot.groupby("ls_bin")[["sw_flag", "post_shift", "sh_mbr"]].mean().round(4).to_string())


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--zip",
        type=Path,
        default=REPO_ROOT / "data_local" / "nmi_model_and_probe_results.zip",
        help="Path to nmi_model_and_probe_results.zip",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=REPO_ROOT / "paper" / "cot_trace_examples",
        help="Output directory for HMM dynamics CSVs",
    )
    args = parser.parse_args()
    if not args.zip.exists():
        raise FileNotFoundError(
            f"Model & probe archive not found at {args.zip}. "
            "Download it from Hugging Face via scripts/download_hf_data.py."
        )
    extract_dynamics(args.zip, args.out_dir)


if __name__ == "__main__":
    main()
