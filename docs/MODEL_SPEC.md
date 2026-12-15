# Model specification

## Versioning and freeze rule

The existing paper model is `legacy-paper-v1`. The revised analysis model is
`model-v2`.

`model-v2` is frozen for implementation by issue #3 and ADR 0003. Here,
"frozen" means that its equations, observation model, fitting topology,
selection rule, primary estimand, and uncertainty procedure may not change
without a new issue and superseding decision record. It does not mean that
model-v2 has passed validation or that any model-v2 result is frozen for a
paper.

`model-v2` must coexist with `legacy-paper-v1`. No existing class, output schema,
artifact, or manuscript source-data table may be silently reinterpreted.
All discrete assignments, seeds, alignment definitions, and synthetic-generator
parameters referenced below are frozen in `configs/model_v2_frozen.yaml`.

## Legacy paper model

The baseline model is a Mixture-of-Agents hidden Markov model over first-stage
choices. Each latent state supplies weights for MBr, MBc, MFr, MFc, and a
fixed-axis Stage-1 bias. Its reward controller was designed for a reduced task
without a free second-stage choice. The authoritative legacy equations are in
`paper/manuscript/sn-article.tex` and the vendored Julia implementation under
`third_party/MixtureAgentsModels/src/`.

The legacy model remains a reproducible comparison. It is not an
implementation of model-v2.

## Frozen model-v2 computational core

### Observations and session resets

Each observed trial is

\[
(a^1_t,s^2_t,a^2_t,r_t,o^1_t,o^2_t),
\]

where `o1` and `o2` record the randomized option order at each decision stage.
All learned quantities and the HMM initial distribution reset at the documented
session boundary. The environment transition and reward kernels are known task
events, not fitted cognitive-model parameters.

The raw JSONL is not ordered by session because sessions were written
concurrently. A model-v2 loader must join Stage-1 and Stage-2 records by the
exact key `(model, condition, global_session_index, round)`, require exactly one
valid row of each stage, verify their duplicated trial fields agree, and only
then sort by `(global_session_index, round)`. Duplicate, missing, mismatched, or
out-of-range records are fatal validation errors, not silently dropped trials.
The frozen baseline must resolve to exactly 50 sessions x 250 complete trials
in every cell before fitting.

### Experimenter-reconstructed Daw-style transition representation

Model-v2 uses one prespecified two-hypothesis representation. Counts of observed
`(a1, s2)` pairs through trial `t-1` score the two complementary 0.70/0.30
mappings; the higher-scoring mapping defines `T_hat_t`. With no evidence,
`T_hat_t` is 0.50/0.50. On a later exact score tie, the preceding mapping is
retained.

This is an **experimenter-reconstructed canonical/Daw-style representation**.
The neutral initialization and retain-the-previous-mapping tie rule are
prespecified implementation conventions of this project, not attributed to
Daw et al. as a verbatim participant update rule.

### Shared Stage-2 reward learning and Stage-1 controllers

Initialize all four Stage-2 action values to 0.5. Only the chosen local action
receives the terminal delta update

\[
Q^2_{t+1}(s^2_t,a^2_t)=Q^2_t(s^2_t,a^2_t)
+\alpha_2\{r_t-Q^2_t(s^2_t,a^2_t)\},
\]

with all unchosen values unchanged. The update is performed after both current
choices have entered the likelihood.

The hard-max Bellman MBr advice is

\[
Q^{1,MBr}_t(a^1)=\sum_s\hat T_t(s\mid a^1)
\max_{a^2}Q^2_t(s,a^2).
\]

The MFr advice is a cached first-stage value with one combined
SARSA(`lambda`) update, evaluated using the pre-reward `Q2` value:

\[
Q^{1,MFr}_{t+1}(a^1_t)=Q^{1,MFr}_t(a^1_t)+\alpha_1
\left[Q^2_t(s^2_t,a^2_t)-Q^{1,MFr}_t(a^1_t)
+\lambda\{r_t-Q^2_t(s^2_t,a^2_t)\}\right].
\]

MFc and MBc are respectively the reward-independent Stage-1 action-history and
transition-composed state-visitation controllers. R2 and C2 are the local
reward-value and local choice-history controllers at Stage 2.

### Prespecified controller scaling and display-position nuisance terms

Before entering the Stage-1 utility, fixed-axis advice contrasts are divided by
their prespecified maximum structural ranges:

\[
\widetilde{\Delta MBr}_t=\Delta MBr_t/0.4,\qquad
\widetilde{\Delta MBc}_t=\Delta MBc_t/0.4,
\]

while `Delta MFr` and `Delta MFc` are left on their native unit range. This
scaling is fixed before fitting and before regularization; it is not estimated
from a fold or from the full dataset.

Let `d1_t=+1` when the positive fixed-axis Stage-1 option is listed first and
`-1` otherwise. Let `d2_t` be the analogous reached-room Stage-2 indicator.
Each model-by-condition fit includes signed nuisance coefficients `rho1` and
`rho2`:

\[
\operatorname{logit}p(a^1_t=+\mid z_t=k,H_t)=
b^1_k+\sum_{c\in\{MBr,MFr,MBc,MFc\}}\beta^1_{k,c}
\widetilde{\Delta c}_t+\rho_1d^1_t,
\]

\[
\operatorname{logit}p(a^2_t=+\mid s^2_t,H_t)=
b^2_{s^2_t}+\beta^2_R\Delta Q^2_t+
\beta^2_C\Delta C^2_t+\rho_2d^2_t.
\]

For MFr and MFc, `tilde(Delta c)=Delta c`. Semantic fixed-axis biases and
display-position effects are distinct. Both `rho` coefficients are shared
across HMM states. R2, C2, and `rho2` are shared across reached rooms; only the
two explicitly room-specific Stage-2 semantic intercepts differ by room.

### Stage-1-only HMM

All learned task quantities are shared across latent states. Only MBr, MFr,
MBc, MFc, and the Stage-1 fixed-axis intercept are dynamically controlled by
`z_t`. Stage-2 R2, C2, room intercepts, and display-position coefficient are
shared across HMM states.

The complete trial likelihood is

\[
p(a^1_t,a^2_t\mid z_t,H_t)=
p(a^1_t\mid z_t,H_t)p(a^2_t\mid s^2_t,H_t).
\]

Thus Stage-2 choice remains in the likelihood, estimates the shared Stage-2
policy, and determines the chosen-action `Q2` and SARSA targets. Conditional on
parameters, its likelihood factor is identical for every `z_t` and therefore
cancels from the posterior odds over `z_t`. The latent state is strictly a
Stage-1 behavioral policy regime. Stage-2 choices may still influence the
jointly fitted shared parameters, especially `alpha2`; "does not participate in
the posterior" means no direct Stage-2 emission factor in conditional
trial-level state odds, not parameter-estimation independence.

For `K>1`, factor transition row `k` into its self-transition probability and
its conditional switch destination:

\[
q_k=A_{kk},\qquad v_{kj}=\frac{A_{kj}}{1-q_k}\quad(j\ne k),
\]

and use the K-comparable interior prior

\[
q_k\sim\operatorname{Beta}(9,3),\qquad
v_{k,-k}\sim\operatorname{Dirichlet}
\left(\left[1+\frac{2}{K-1}\right]\mathbf 1_{K-1}\right).
\]

The Beta prior has mode 0.8 and fixed excess concentration 10; the conditional
switch prior has uniform mode and fixed excess concentration 2. These targets
and strengths are identical across `K`, and every free concentration parameter
is greater than one, so the MAP objective has no Dirichlet boundary singularity.
The old fixed diagonal pseudo-count and `Dirichlet(10 p^(K))` prior are not used.
For `K=1`, `A=[1]` and `pi=[1]`. For `K>1`, initial probabilities use
`pi ~ Dirichlet([1 + 2/K] 1_K)`, a uniform-mode prior with fixed excess
concentration 2 and no flat-simplex boundary optimum.
Prior-predictive checks of occupancy and persistence are mandatory.

The MAP density is defined with respect to the constrained parameters `q`, `v`,
and `pi`: evaluate the written Beta/Dirichlet log densities after mapping the
optimizer coordinates to those parameters, and **do not** add a
change-of-variables Jacobian. Logit/softmax coordinates are numerical devices,
not a redefinition of the MAP estimand. With this convention the `Beta(9,3)`
penalty has its intended mode at `q=0.8`.

Learning and trace parameters are logistic transforms of
`Normal(0, 1.5^2)`. MBr, MFr, and R2 weights are softplus transforms of
`Normal(0, 3^2)`; MBc, MFc, C2, semantic intercepts, and `rho1/rho2` are signed
`Normal(0, 3^2)`. The primary model has no lapse or session random effect.

All MAP fits use float64 L-BFGS-B with supplied analytic/autodiff gradients,
`maxiter=5000`, `ftol=1e-12`, `gtol=1e-6`, and `maxls=50`. A restart is valid
only with finite objective/gradient and either optimizer success or final
gradient infinity norm at most `1e-5`. Routing uses 20 starts and each selected
outer-training refit uses 50. One start is the deterministic neutral start;
for it, learning/trace raw logits and signed coefficients are zero,
non-negative-weight raw parameters are `softplus_inverse(1)`, `pi` is uniform,
and `q=0.8` with uniform `v`. Remaining starts draw learning/trace logits and
signed coefficients from `Normal(0, 0.5^2)`, non-negative-weight raw parameters
from `Normal(softplus_inverse(1), 0.5^2)`, `pi` from its frozen interior prior,
and `A` rows from the frozen `q ~ Beta(9,3)` and conditional-`v` prior, with
their exact config seed and initial vector saved. At an exact hard-max tie,
the forward value remains the hard maximum and its subgradient is split equally
among maximizing local actions; action-label permutation tests must verify this
convention.

## Frozen fitting and selection topology

The primary analysis contains eight independent pooled-session fits: one for
each of four model families by two conditions. Each fit pools its 50 sessions,
resets the sequential state at session boundaries, and estimates its own `K`,
learning parameters, Stage-1 state profiles, HMM dynamics, shared Stage-2
policy, and position nuisance coefficients. No parameter or state label is
shared across model families or conditions.

All paper-facing selection and scoring use one nested session-held-out design:

1. assign the 50 matched global-session/environment-seed clusters to five fixed
   outer folds, identically across all eight cells;
2. within each outer-training set only, use four fixed inner folds and evaluate
   every `K=1,...,6`;
3. select `K` by maximum mean held-out **Stage-1 log likelihood per valid
   Stage-1 trial** across inner folds; candidates within the frozen numerical
   tolerance of the maximum select the smaller `K`;
4. select `K` separately for the full and refitted no-MBr models;
5. refit each candidate at its selected `K` on the complete outer-training set
   and score the untouched outer-test sessions;
6. use only the outer-training full-model fit to generate behavioral quantities
   and activation targets for its outer-test sessions.

The exact fold assignment, seed derivation, and `1e-8` nats/trial numerical-tie
rule are defined in `configs/model_v2_frozen.yaml`; no implementation may choose
or reshuffle them after viewing a fit.

For an activation outer fold, that same behavioral fit generates targets for
both its own probe-training sessions and the outer-test sessions. Probe-training
targets are in-sample with respect to behavioral parameter fitting; outer-test
targets are OOF. Training a probe from a global table of targets produced by
other outer folds is forbidden because those behavioral fits may have used the
current activation-test sessions. State-probability targets are omitted unless
the cross-restart and cross-outer-fold state gate below passes.

Outer folds are used only for final out-of-fold scoring and target generation.
They do not select `K`, preprocessing, hyperparameters, state labels, or probe
settings. A later all-session descriptive fit cannot replace an OOF estimate.

## Frozen estimands and uncertainty

The primary planning outcome is

\[
\Delta CVLL^{S1}_{MBr}/trial=
\frac{\sum_{i,t\in OOF}\left[
\log p_{full}(a^1_{it})-\log p_{noMBr}(a^1_{it})\right]}
{N^{valid}_{S1}},
\]

where full and no-MBr are refitted and each uses its own inner-selected `K`.
Scores use natural logarithms. Stage-2 and joint log likelihoods are required
diagnostics, not planning outcomes.

The standardized effective MBr contribution is the primary magnitude estimand.
For held-out session `i`, it is uniquely defined in logit units as

\[
MBr^{effective}_i=\frac{1}{T_i}\sum_t\left|
\sum_k p(z_{it}=k\mid H_{i,<t})\,\beta^k_{MBr}
\frac{\Delta MBr_{it}}{0.4}\right|.
\]

The state weights are predictive probabilities before the current Stage-1
choice; filtered or smoothed probabilities are not permitted for this primary
magnitude. PDI is secondary/descriptive and cannot substitute for `Delta CVLL`.

Uncertainty uses 10,000 matched cluster-bootstrap replicates. One bootstrap unit
is the global-session/environment-seed cluster and carries all available
model-by-condition cells together. Clusters are sampled with replacement from
the 50 global clusters; statistics are recomputed from session-level OOF
contributions, using a config-recorded bootstrap seed and percentile 95%
intervals. Models are not refit inside the bootstrap. Fold-to-fold variation is
a diagnostic and is never the confidence interval. These intervals quantify
matched-session/environment sampling uncertainty conditional on the fitted OOF
predictions; they do not include optimizer, parameter-estimation, or `K`-selection
uncertainty, which are assessed separately by restart and recovery analyses.

## State interpretation gate

State labels are not shared by construction. Within each outer-training fit,
restart solutions may be Hungarian-matched using Stage-1 controller profiles;
held-out data must never determine that alignment. Cross-condition occupancy or
dwell comparisons may be reported only when:

1. synthetic generators at the selected `K` show adequate label/state
   recovery under the same fitting procedure;
2. restart solutions show stable aligned controller profiles and state paths;
3. all five outer folds within each full-model cell select the same `K`;
4. same-ranked canonical outer-fold profiles meet the frozen cosine gate;
5. the compared cells have the same supported `K` and their same-ranked
   canonical profiles meet the frozen cosine gate.

If any gate fails, report only state-free predictive and controller estimands.
Latent dwell is a model-implied summary and recovery target, not an observed
posterior-predictive check.

The alignment profile is exactly the L2-normalized vector
`(beta_MBr, beta_MFr, beta_MBc, beta_MFc)` in logit-coefficient units after the
fixed advice scaling; it excludes semantic/display biases and all Stage-2
parameters. Hungarian cost is one minus cosine similarity, with the frozen
tie-break in `configs/model_v2_frozen.yaml`. A profile below the frozen norm
tolerance fails the gate. Hungarian matching is used only among restarts of the
same outer-training fit. Each fit then assigns its paper-facing state ranks by
the config's descending lexicographic controller-coefficient order, using no
other fold or condition; cross-fold/condition gates compare the same canonical
rank and never rematch it using data that could contain a current test session.
A complete four-coefficient tie fails alignment rather than falling back to an
arbitrary optimizer label. Restart path stability uses Viterbi-path ARI.
Paper-facing OOF occupancy is the mean smoothed marginal probability under the
outer-training parameters; dwell is the within-session mean contiguous Viterbi
run length. A state absent from a session's Viterbi path is missing, not a
zero-length dwell. A dwell contrast requires at least 40 matched sessions with
a defined dwell in both conditions. Pre-choice activation targets remain
predictive probabilities and never use these smoothed summaries. Fold and
condition comparisons use the leakage-free canonical ranks fixed in
`configs/model_v2_frozen.yaml`.

## Posterior-predictive contract

Two exercises must be named and reported separately:

- **teacher-forced one-step prediction:** condition on the observed history and
  reached Stage-2 state, then evaluate or simulate the next choices without
  replacing the recorded environment trajectory;
- **closed-loop simulation:** instantiate the tracked task environment with its
  0.70/0.30 transition kernel and exact bounded reward-drift implementation;
  simulated choices determine reached states, rewards, future learned values,
  and later choices. It must also reproduce the configured Stage-1 and Stage-2
  option-order randomization and feed the resulting `d1/d2` covariates into the
  fitted choice policies; `TwoStepEnv` alone is not the complete simulator.

Neither exercise may present fitted latent-state dwell as an observed-data PPC.
Closed-loop runs must record the environment config, seeds, and simulator commit.

## Validation and provenance gates

Model-v2 is not paper-ready until it passes equation/indexing tests, synthetic
parameter and state recovery, model recovery, restart stability, the nested-CV
contract, teacher-forced and closed-loop predictive checks, negative controls,
and an independent estimand/source-data audit. Every output must record its
issue, commit, immutable config, folds, seeds, commands, input IDs/checksums,
runtime, convergence and exclusion counts, stage-specific OOF scores, selected
`K` for each outer fold and candidate, and output checksums.

Minimum numerical gates are prespecified: deterministic equation fixtures pass
at absolute tolerance `1e-10`; finite-difference gradients away from hard-max
ties have maximum relative error `1e-4`; at least 80% of the 50 final starts lie
within `1e-4` nats per valid Stage-1 trial of the best aligned objective basin;
and state-level reporting additionally requires synthetic adjusted Rand index
at least 0.80, occupancy mean absolute error at most 0.05, and self-transition
mean absolute error at most 0.05 in the prespecified moderate/strong state-signal
generators. At least 100 no-MBr synthetic replicates must have empirical
one-sided false-positive rate at most 0.05 for the primary `Delta CVLL` claim,
and at least 100 prespecified strong-MBr replicates must achieve at least 0.80
positive-detection rate. Failing a gate blocks the corresponding claim; it must
not be repaired by changing the frozen model after viewing real-data results.
For both synthetic rates, a positive detection means that the lower endpoint
of the prespecified percentile 95% interval for `Delta CVLL` is greater than
zero; no alternative threshold may be chosen after simulation.
The task, controller parameters, state-profile templates, replicate counts,
folds, and all random-seed rules for these checks are the immutable values in
`configs/model_v2_frozen.yaml`. “Moderate,” “strong,” and “no-MBr” may not be
redefined after fitting real data. Each generator must yield at least 95%
valid replicate fits; otherwise its gate fails. Metric aggregation and invalid-
replicate handling are also frozen in that config.

The frozen implementation scope contains only the controller family, transition
representation, value updates, Stage-1 HMM, and fitting topology defined above.
An implementation agent must not add alternative representations, controller
families, value backups, or latent topologies under issue #3.

The decision to replace or supplement the legacy model in manuscript analyses
will be made only after validation and recorded in a later result-bearing ADR.
