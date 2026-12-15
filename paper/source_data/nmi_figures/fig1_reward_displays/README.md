# Figure 1 reward displays

Issue #28 supplies two compact, editable Figure 1 assets with deliberately
different meanings.

## Four-model reward-rate inset

`reward_rate_by_model_condition_trial.csv` contains the empirical probability
of obtaining reward at each trial, calculated across all 50 frozen sessions
within each model and condition. The adapter's signed `-1/+1` reward field is
converted to literal `0/1` before aggregation. The SVG displays the prespecified
centered 11-trial moving mean; the unsmoothed trial mean and reward count remain
in the same table.

This panel is descriptive. It carries no significance test and does not treat
trials as independent replicates.

## Four-option reward-drift inset

`reward_schedule.csv` contains the true pre-outcome reward probability for
DAX, FEN, MOP and ZIG across representative global session 1 (environment seed
12346). It is an environment schedule, not a model output. The same schedule is
shared by all four models and both conditions; `panel_model_mapping.csv` records
that matching explicitly.

`raw_schedule_validation.json` checks the reconstructed probability against
the chosen option's recorded `reward_prob` for all 250 trials in each of the
eight frozen model-condition cells.

## Rendering

```bash
uv run python scripts/figures/render_fig1_reward_displays.py \
  --source-dir paper/source_data/nmi_figures/fig1_reward_displays \
  --output-dir /path/to/versioned/figure-render
```

The renderer writes editable SVG, vector PDF and 600-dpi PNG companions. The
four-model SVG is 86 x 48 mm; the four-option SVG is 86 x 25 mm.

