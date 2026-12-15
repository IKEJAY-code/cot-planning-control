# Data dictionary

## `reward_rate_by_model_condition_trial.csv`

- `model_key`, `model_label`: stable machine and display identifiers.
- `model_color`: exact model accent used by the Figure 1 renderer and Figure 5.
- `condition`: `cot` or `nocot`.
- `trial`: within-session trial, 1-250.
- `reward_probability`: mean binary reward across 50 sessions at that trial.
- `n_sessions`: number of contributing sessions; fixed at 50.
- `n_reward`: sessions receiving reward on that trial.
- `reward_probability_smoothed`: centered 11-trial moving mean of
  `reward_probability`; truncated windows are used at the first and last five
  trials.
- `smoothing_window_trials`: fixed display window, 11.

## `reward_schedule.csv`

- `global_session_index`: representative matched session index, 1.
- `environment_seed`: base seed plus global session index, 12346.
- `trial`: within-session trial, 1-250.
- `option`: Stage-2 button, `DAX`, `FEN`, `MOP` or `ZIG`.
- `reward_probability`: true probability used before drawing that trial's
  binary outcome and before applying the subsequent drift step.

## `panel_model_mapping.csv`

- `panel_order`: reading order in the 2 x 2 model inset.
- `model_key`, `model_label`, `model_color`: panel identity and exact accent.
- `source_config`, `source_config_sha256`: immutable task-configuration
  provenance.
- `global_session_index`, `environment_seed`: shared representative schedule.
- `schedule_is_shared_across_models`: always `true`.

