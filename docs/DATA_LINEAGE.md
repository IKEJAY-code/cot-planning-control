# Data Lineage & Reproducibility Map

This document traces **every plotted number and manuscript statistic** from its
raw experimental source through the exact frozen script and derived table.

## End-to-End Pipeline

```text
[Stage 1] Raw LLM Rollouts (4 families × 2 conditions × 50 sessions × 250 trials × 2 stages = 200,000 calls)
    configs/two_step_devaluation_*.yaml  +  src/reversal_llm/two_step_runner.py
    ──► Hugging Face: archives/nmi_raw_trajectories.zip (baseline-v1, 807 MB, SHA-256 verified)
           │
           ├──► [Stage 2A] CoT Transcript Mining (CPU, ~15 s)
           │        scripts/analysis/mine_cot_transcripts.py
           │        ──► paper/cot_trace_examples/cot_stage1_descriptive_50k.csv.gz     (50,000 rows)
           │        ──► paper/cot_trace_examples/cot_verbal_audit_50k.csv.gz           (49,800 rows)
           │        ──► paper/cot_trace_examples/cot_deep_mining_50k.csv.gz            (49,800 rows)
           │        ──► paper/cot_trace_examples/cot_thought_progression_20bin.csv.gz    (7,391 rows)
           │        ──► paper/cot_trace_examples/gemma4_session0_ethogram.csv            (250 rows)
           │        ──► paper/cot_trace_examples/verified_conflict_excerpts.md           (verbatim quotes)
           │
           ├──► [Stage 2B] 64-bit JAX Nested-CV MoA-HMM Fitting (K = 1..6, Full vs. No-MBr)
           │        configs/model_v2_frozen.yaml  +  src/reversal_llm/model_v2/
           │        ──► Hugging Face: archives/nmi_model_and_probe_results.zip
           │              ├─ model-v2-runs/20260831_6_model-v2_01e2c45/                 (42,400 restarts, 40 outer refits)
           │              ├─ model-v2-planning-conflict-analyses/20260908_36_*/         (trial conflict table)
           │              └─ model-v2-planning-source-analyses/20260907_33_*/           (fit-local mode profiles)
           │                    │
           │                    ├──► scripts/analysis/extract_hmm_dynamics.py (CPU, ~12 s)
           │                    │      ──► paper/cot_trace_examples/moa_hmm_trial_dynamics_100k.csv.gz (100,000 OOF trials)
           │                    │      ──► paper/cot_trace_examples/moa_hmm_fold_dwell_stats.csv       (40 outer folds)
           │                    │
           │                    └──► scripts/figures/builders/build_fig*.py
           │                           ──► paper/source_data/nmi_figures/fig1..fig4 & nmi_extended_data/ed1..ed2
           │
           └──► [Stage 2C] Teacher-Forced Hidden-Layer Activation Extraction & PCA-Ridge Linear Probing (175 layers)
                    configs/model_v2_planning_representation_v5_frozen.yaml  +  src/reversal_llm/activation_v3/
                    ──► Hugging Face: archives/nmi_model_and_probe_results.zip
                          └─ model-v2-planning-representation-runs/20260907_32_*/       (680 OOF probe files + layer curves)
                                │
                                └──► scripts/figures/builders/build_figure5_source_data_v2.py & build_extended_data_figure3/4
                                       ──► paper/source_data/nmi_figures/fig5_v5 & nmi_extended_data/ed3..ed4

[Stage 3] Publication Figure Rendering (All 11 Vector PDFs + SVGs + 300-DPI PNGs)
    scripts/reproduce_all_figures.py  ──► outputs/figures/{Figure1..6, ExtendedDataFigure1..5}.{pdf,svg,png}
```

---

## Figure-by-Figure Source Table & Script Map

| Manuscript Figure | Rendering Script | Source Data Inputs | External HF Archive Needed? |
|---|---|---|---|
| **Figure 1** (Task, drift, reward rate) | `scripts/figures/render_fig1.py` | `paper/source_data/nmi_figures/fig1_reward_displays/{reward_schedule,reward_rate_by_model_condition_trial}.csv` | No (offline) |
| **Figure 2** (Stay patterns, 4-strategy weights, ternary simplex, 400-session barcode) | `scripts/figures/render_fig2.py` | `paper/source_data/nmi_figures/fig2_model_v2_dominance_20260902/figure2v2_{stay_summary,stay_metrics,decomposition_session,planning_summary}.csv` | No (offline) |
| **Figure 3** (Within-thought progression, verbal rule discovery, conflict adjudication, verbatim trace) | `scripts/figures/render_fig3.py` | `paper/source_data/nmi_figures/fig3_planning_conflict_issue36/*.csv` + `paper/cot_trace_examples/cot_{deep_mining_50k,thought_progression_20bin,verbal_audit_50k}.csv.gz` | No (offline) |
| **Figure 4** (Latent-mode drift, loss-streak switching, steady vs. switch `<think>` wavering, mode dominance & trial rank) | `scripts/figures/render_fig4.py` | `paper/source_data/nmi_figures/fig4_planning_source_issue34/*.csv` + `paper/cot_trace_examples/moa_hmm_trial_dynamics_100k.csv.gz` | Yes (`nmi_model_and_probe_results.zip` or `moa_hmm_trial_dynamics_100k.csv.gz`) |
| **Figure 5** (175-layer profiles, reasoning increment ladder, 4-strategy decoding, encoding–control dissociation, trial-level probe–behaviour link) | `scripts/figures/render_fig5.py` | `paper/source_data/nmi_figures/fig5_v5/*.csv` + `fig3_planning_conflict_issue36/*.csv` + `moa_hmm_trial_dynamics_100k.csv.gz` + `data_local/nmi_model_and_probe_results.zip` | Yes (`nmi_model_and_probe_results.zip`) |
| **Figure 6** (Four-level single-session dissection: Gemma4-12B Session 45, Trials 1–250) | `scripts/figures/render_fig6.py` | `data_local/nmi_model_and_probe_results.zip` (outer fold 0 `activation_targets_test.npz`, `raw_state_diagnostics_test__not_paper_facing.npz`, Layer-48 `oof_trial_predictions.csv`) + `assets/icons/*.svg` | Yes (`nmi_model_and_probe_results.zip`) |
| **Extended Data Fig. 1** (Nested-CV $K$ selection) | `scripts/figures/render_ed1_to_ed4.py` | `paper/source_data/nmi_extended_data/ed1_model_selection_v1/*.csv` | No (offline) |
| **Extended Data Fig. 2** ($K$-robustness: selected-$K$, $K=3$, $K=5$) | `scripts/figures/render_ed1_to_ed4.py` | `paper/source_data/nmi_extended_data/ed2_k_robustness_v1/*.csv` | No (offline) |
| **Extended Data Fig. 3** (4-strategy representation reorganization) | `scripts/figures/render_ed1_to_ed4.py` | `paper/source_data/nmi_extended_data/ed3_representation_reorganization_v1/*.csv` | No (offline) |
| **Extended Data Fig. 4** (Circular-shift alignment negative control) | `scripts/figures/render_ed1_to_ed4.py` | `paper/source_data/nmi_extended_data/ed4_trial_alignment_v1/*.csv` | No (offline) |
| **Extended Data Fig. 5** (Verbalized rule vs. Stage-1 stay probability & hesitation) | `scripts/figures/render_ed5.py` | `paper/cot_trace_examples/cot_verbal_audit_50k.csv.gz` | No (offline) |

---

## Derived Table Definitions (`paper/cot_trace_examples/`)

| File | Rows | Upstream Input | Generating Script | Exact Definitions |
|---|---|---|---|---|
| `cot_stage1_descriptive_50k.csv.gz` | 50,000 | `nmi_raw_trajectories.zip` | `scripts/analysis/mine_cot_transcripts.py` | Every Stage-1 CoT call (4 models × 50 sessions × 250 trials): Stage-1/2 choices, transition type, reward, reasoning length (`cot_chars`), `prev_rare_win`, `stay_prev`. |
| `cot_verbal_audit_50k.csv.gz` | 49,800 | `nmi_raw_trajectories.zip` | `scripts/analysis/mine_cot_transcripts.py` | Trials 2–250: deterministic regex indicators for transition-mapping verbalization (`verbal_struct`), mention of both rooms (`both_rooms`), and self-correction/hesitation count (`n_hesit`). |
| `cot_deep_mining_50k.csv.gz` | 49,800 | `nmi_raw_trajectories.zip` | `scripts/analysis/mine_cot_transcripts.py` | Trials 2–250: explicit `KIP→RED`/`LUM→BLUE` rule statement (`knows_rule`), tentative action mentions (`n_tent`), mid-thought flips (`n_sw_thought`), planning consideration (`consid_plan`), arithmetic expressions (`n_math`), exploration citations (`has_explore`). |
| `cot_thought_progression_20bin.csv.gz` | 7,391 | `nmi_raw_trajectories.zip` | `scripts/analysis/mine_cot_transcripts.py` | Rare-transition-rewarded CoT trials (`cot_len >= 50`): 20 normalized character-progress bins (`b00`–`b19`) tracking running action lean (`+1` = planning switch, `-1` = non-planning stay), plus `ever_plan`, `first_plan_pos`, `last_plan_pos`. |
| `gemma4_session0_ethogram.csv` | 250 | `nmi_raw_trajectories.zip` | `scripts/analysis/mine_cot_transcripts.py` | Trial-by-trial behavioral and CoT-length ethogram for Gemma4-12B Session 0. |
| `verified_conflict_excerpts.md` | — | `nmi_raw_trajectories.zip` | `scripts/analysis/mine_cot_transcripts.py` | Verbatim paired rare-win conflict excerpts from Gemma4-12B Session 0 (Round 49 non-planning stay vs. Round 54 planning flip), assertion-checked against raw transcripts. |
| `moa_hmm_fold_dwell_stats.csv` | 40 | `nmi_model_and_probe_results.zip` | `scripts/analysis/extract_hmm_dynamics.py` | Per-fold HMM self-transition diagonal mean, expected dwell time, realized Viterbi switch rate, median/mean Viterbi run length, and mean normalized posterior entropy across all 4 models × 2 conditions × 5 outer folds. |
| `moa_hmm_trial_dynamics_100k.csv.gz` | 100,000 | `nmi_model_and_probe_results.zip` | `scripts/analysis/extract_hmm_dynamics.py` | Every held-out OOF Stage-1 trial (4 models × 2 conditions × 50 sessions × 250 trials): Viterbi state, switch flag, total-variation posterior shift $\frac{1}{2}\sum_k |\gamma_{t,k} - \gamma_{t-1,k}|$, normalized entropy, posterior-weighted $\beta$ and effective logit shares, and consecutive omission streak (`loss_streak`). |
