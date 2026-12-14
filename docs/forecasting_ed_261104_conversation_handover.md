# Forecasting work handover: `forecasting_ed_261104`

Last updated: 2026-12-11

Branch: `forecasting_ed_261104`

Reference baseline for the notebook-45 results below: `3a78318`

## Purpose

This document summarises the forecasting work developed through this conversation so that a future chat can recover the technical context without replaying the full discussion. The work began with a joint position/trajectory and hierarchical skill forecaster, progressed through alternative coordinate systems and transition-aware sampling, and most recently focused on regularised, skill-only transition forecasting.

The central model family combines a typed graph encoder with causal temporal convolutional networks (TCNs) and separate forecast horizons at approximately +1 s, +2 s, and +5 s. Notebook 50 applies notebook 45's horizon-conditioned, transition-gated mixture-of-experts (MoE) skill forecaster to notebook 49's natural-plus-rare, train-only-augmented dataset. Notebook 51 is the latest controlled architecture experiment and adds a small gate-specific temporal adapter.

## Notebook lineage

| Notebook | Role | Important details |
|---|---|---|
| `32_continue_notebook31_pilots_and_generate_corpus.ipynb` | Generate the underlying flight corpus | Source simulations used by the later preparation notebooks. |
| `33_prepare_joint_relative_motion_skill_forecasting.ipynb` | Prepare joint motion and skill data | Includes configurable polling for an upstream receipt/file: retry after 60 seconds by default and fail after 24 hours by default. If the file appears, preparation continues normally. |
| `34_train_joint_motion_skill_hgt_horizon_tcn.ipynb` | First joint HGT/TCN training notebook | Joint trajectory and skill forecasting with one horizon-specific temporal path per forecast horizon. |
| `35_train_joint_motion_skill_separate_horizon_tcns.ipynb` | Separate motion/skill temporal paths | Six TCN blocks in total: motion and skill TCNs for each of the three horizons. |
| `36_train_joint_motion_skill_efficient_six_tcns.ipynb` | Efficiency-oriented joint model | Faster epoch implementation, adjustable motion and skill loss weights, and recommendations for further skill improvements. Default skill loss weight was 1.5 times the motion loss weight. |
| `37_prepare_transition_aware_joint_forecasting.ipynb` | Transition-aware data preparation | Adds transition/intent supervision and priority information for mixed minibatches. Natural-to-priority draw ratio is configurable. |
| `38_train_transition_aware_mixed_six_tcns.ipynb` | Train with transition supervision and mixed sampling | Per-epoch diagnostics were repaired so interactive notebook execution displays them reliably. Batch sizing/data loading were reviewed for GPU efficiency. |
| `39_prepare_heading_relative_spherical_transition_forecasting.ipynb` | Spherical-coordinate preparation | Converts relative geometry to range/bearing/elevation, with all angular quantities relative to the observer aircraft's heading. |
| `40_train_heading_relative_spherical_transition_six_tcns.ipynb` | Train on notebook-39 data | Six-TCN joint motion/skill network consuming the heading-relative spherical representation. |
| `41_prepare_absolute_bearing_log_range_transition_forecasting.ipynb` | Absolute-bearing preparation | Bearings/headings are north-referenced before sine/cosine encoding. Positive range and speed values use physically interpretable `log1p` scaling. Explicit altitude remains as a linearly scaled feature. |
| `42_train_absolute_bearing_log_range_six_tcns.ipynb` | Train the absolute-bearing joint model | Graph node width 72 and final projection width 128; joint motion and skill heads. |
| `43_train_regularised_skill_only_absolute_bearing_three_tcns.ipynb` | Regularised skill-only baseline | Removes trajectory prediction. Uses two graph message-passing layers and three independent skill TCNs, one per horizon. |
| `44_train_transition_weighted_skill_only_absolute_bearing_three_tcns.ipynb` | Transition-weighted skill-only model | Extends notebook 43 by upweighting examples whose endpoint skill differs from the current skill. Default changed-example multiplier: 2.5. |
| `45_train_horizon_conditioned_transition_gated_skill_moe.ipynb` | Transition-gated skill MoE | Uses a learned current-skill distribution, transition gate, changed-destination expert, shared TCN, and horizon embeddings. Includes independent gate-loss weights for +1 s, +2 s, and +5 s. |
| `46_generate_rare_skill_forecasting_corpus.ipynb` | Generate a targeted rare-skill corpus | Runs randomized notebook-32-style NN duels for at most 12 wall-clock hours, retains at most 5,000 physical flights, and writes a flight only when either aircraft exhibits a configured rare skill. |
| `47_prepare_60_20_20_absolute_bearing_transition_forecasting.ipynb` | Prepare a 60/20/20 notebook-45 dataset | Creates a grouped 60% train, 20% test, 20% validation split; audits held-out rare-skill and transition-pair support; adds transition supervision; and materialises the absolute-bearing/log-range inputs consumed by notebook 45. |
| `48_train_60_20_20_horizon_conditioned_transition_gated_skill_moe.ipynb` | Train notebook 45's MoE on notebook 47 data | Resolves notebook 47's latest receipt by default, verifies the receipt digest and 60/20/20 manifest split, and otherwise preserves notebook 45's architecture, losses, sampling controls, and validation-based checkpoint selection. |
| `49_prepare_combined_60_20_20_absolute_bearing_transition_forecasting.ipynb` | Combine natural and rare-selected corpora safely | Freezes the natural 60/20/20 grouped assignment, adds every notebook-46 flight to training only, refits training-only scaling and transition priority metadata, and preserves natural-only validation and sealed test partitions. |
| `50_train_combined_60_20_20_horizon_conditioned_transition_gated_skill_moe.ipynb` | Train the MoE on notebook 49 data | Mirrors notebook 48 while resolving notebook 49's receipt and enforcing its notebook-46 train-only provenance and natural-only held-out contract. |
| `51_train_combined_60_20_20_transition_gated_skill_moe_gate_adapter.ipynb` | Gate-adapter ablation of notebook 50 | Retains notebook 50's graph encoder and shared TCN, then adds a configurable 64-channel, dilation-8 residual causal adapter and separate horizon fusion used only by the transition gate. Current-skill, destination and intent paths remain unchanged. |

## Data representation

### Graph and temporal samples

Each example contains a fixed causal history of graph states. Nodes represent the observer aircraft, target aircraft, and relevant friendly/hostile missiles. Typed, directed graph edges encode relations between those entities. Edge direction is source to destination, and edge features describe the source-to-destination relative geometry and kinematics.

The graph encoder operates on each frame. A temporal encoder then consumes the sequence of graph embeddings. Forecast labels are evaluated at the configured +1 s, +2 s, and +5 s endpoints.

### Coordinate-system progression

The early joint notebooks used relative Cartesian geometry. Notebooks 39 and 40 replaced the relative position representation with spherical quantities:

- range;
- bearing represented as `sin(bearing)` and `cos(bearing)`;
- elevation represented as `sin(elevation)` and `cos(elevation)`.

In notebooks 39 and 40, bearings and other angles are relative to the observer aircraft's heading. In notebooks 41 onward, bearings/headings are absolute bearings relative to north before sine/cosine encoding. This distinction should be retained when comparing experiments.

The feature-count increase in the spherical preparations was not merely two features for every angle. It also reflected derived node and edge geometry, replacement/retention choices, validity/presence masks, entity-specific quantities, and angular sine/cosine expansions across several typed relations.

### Scaling and normalisation

The absolute-bearing preparation uses:

```text
range_scaled = log(1 + range / 50_000)
speed_scaled = log(1 + speed / 1_200)
```

This is a dimensionless, monotonic compression of positive, long-tailed values. It preserves zero and reduces the influence of very large range/speed values without requiring a Box-Cox fit. To interpret a predicted scaled value physically, use the corresponding inverse:

```text
x = s * (exp(x_scaled) - 1)
```

Explicit entity altitude is retained and scaled linearly. Wrapped angular features should not be z-scored as raw angles because the discontinuity at ±π is artificial. Angles are encoded with sine/cosine and those continuous components may subsequently be standardised if required. Generic non-angular features can use training-set z-score statistics.

Physical nondimensionalisation does not remove the need for sensible numerical scaling, but the GNN does not require every input to share a physical unit. Learned affine transformations can ingest heterogeneous features; optimisation is nevertheless more stable when magnitudes are controlled.

In earlier range notation, `s_h` denoted the characteristic horizontal scale used to make horizontal range dimensionless.

### Corpus split and sampling

The current corpus contains approximately 10,000 physical flights/scenario groups, split by physical flight rather than individual window:

- training: 4,000 groups;
- validation: 3,000 groups;
- test: 3,000 groups.

Training used roughly 558,000 fixed, non-overlapping 20-frame (approximately 2-second) histories, alternating aircraft/time perspective. Validation and test used denser approximately 1-second origins and contain roughly 1.67 million windows each. This asymmetry is important: much of the apparent data scarcity in training can be relieved by using additional origins from the existing training flights without contaminating group splits.

Priority samples in notebook 37 onward are training windows associated with a skill transition or a bottom-quantile/rare skill according to statistics fitted on the training split. Held-out priority scores are not used to fit the sampler. Mixed minibatches draw both natural-frequency and priority examples. The natural-to-priority ratio is configurable; a 4:1 default was used in the transition-aware work.

Notebook 46 provides a separate way to increase rare-skill exposure at corpus-generation time. Its default filter is the six-class rare set reported by notebook 45: `notch_left`, `notch_right`, `beam_missile_left`, `dive_defense`, `last_ditch_break`, and `defensive_reversal`. Non-matching attempts are rejected in memory before Parquet conversion or disk writes. The resulting corpus is explicitly marked `selection_policy: required_skill_presence`; automatic notebook-33 corpus discovery ignores it so it cannot silently replace natural-distribution data. Pass its path explicitly when it is intentionally used, and never use this selected distribution as validation or test data.

Notebook 47 generalises the grouped splitter while preserving notebook 33's historical 40/30/30 default. Its new preparation uses 60/20/20 physical-flight fractions and a separate split seed. It rejects rare-selected source corpora, fits all scaling/weighting metadata on training only, keeps priority scores zero in held-out data, and records the test partition as sealed until final evaluation. The pre-materialisation audit enforces configurable rare-skill support in both held-out partitions (20 independent flights by default) and reports shortfalls against a preferred 50-flight target. Transition preparation also writes current-skill → destination-skill support by independent flight for targeted corpus planning.

Notebook 48 is the training entry point for notebook 47's output. Unlike notebook 45, its default receipt is `artifacts/joint_motion_skill_60_20_20/latest_dataset.json`; it fails early if the resolved manifest is not 60/20/20. The existing `BVR_JOINT_ABSOLUTE_BEARING_TRANSITION_FORECAST_DATA` directory override remains available for deliberate runs, subject to the same split check. Its experiment outputs use a separate 60/20/20 artifact root so they cannot overwrite notebook-45 run receipts.

Notebooks 49 and 50 provide the combined-corpus experiment. Notebook 49 first prepares the natural corpus exactly as notebook 47, then namespaces and appends notebook 46's selected flights to training only. It recomputes feature and motion-target scaling over retained histories from the combined training data and refits transition rarity/priority metadata there; natural validation and test samples are unchanged. The manifest records both source hashes and per-sample provenance, allowing transition targets to be recovered from the appropriate source decision stream. Notebook 50 rejects any dataset that lacks the notebook-46 `required_skill_presence`/`train only` contract or contains supplemental flights in validation or test.

Notebook 51 isolates temporal specialisation for the weakest component observed in notebook 50: the transition gate. The common 128-channel TCN remains the trunk for every output. A gate-only 128→64 projection, one two-convolution causal residual block, and 64→128 residual projection feed a gate-specific horizon-fusion layer. Defaults use dilation 8 and add only a small fraction of the capacity that three independent full TCNs would require. The adapter is configured by `BVR_SKILL_MOE_GATE_ADAPTER_WIDTH` and `BVR_SKILL_MOE_GATE_ADAPTER_DILATION`.

Some rare skills have very few independent training flights despite many overlapping windows. Approximate physical-flight counts observed during analysis included:

- `notch_right`: 55–59;
- `defensive_reversal`: 80–83;
- `last_ditch`: 116–118;
- `notch_left`: 160–165;
- `dive_defense`: 169–174;
- `beam_missile_left`: 205–209;
- `launch`: 241–309.

Independent flight count, not just window count, is the limiting sample-size measure for generalisation.

## Model architectures

### Graph encoder

The later notebooks use an HGT-v2-style typed graph encoder with:

- two graph message-passing layers;
- node embedding width 72;
- four attention heads;
- a final graph projection width 128.

The graph layers exchange messages over the typed directed aircraft/missile relations. The exact set of available relations depends on which entities are present, with masks handling missing nodes or features. The encoder produces one temporal embedding per input frame.

### TCN blocks

The TCNs are causal one-dimensional convolutions over history. The discussed configuration uses kernel size 3 and dilation sequence 1, 2, 4, and 8, with two convolutions at each dilation. Residual connections, normalisation, nonlinear activations, and dropout support optimisation and regularisation.

Its receptive field is 61 frames:

```text
R = 1 + 2 * (kernel_size - 1) * sum(dilations)
  = 1 + 2 * 2 * (1 + 2 + 4 + 8)
  = 61
```

The receptive field is the maximum number of past input positions that can influence an output. A 61-frame theoretical receptive field is not inconsistent with a 51-frame input: the final temporal state can see the whole available history, while positions beyond the beginning are padding rather than future information.

The activation-memory factor is an estimate of how much training memory intermediate activations, gradients, and saved backward-pass tensors consume relative to static input/parameter storage. It is an engineering multiplier, not a learned model parameter.

Notebook 43 has three independent skill TCN blocks, one per forecast horizon. The earlier six-TCN joint models have separate motion and skill blocks at each horizon. Notebook 45 instead uses one shared 128-channel TCN plus a learned horizon embedding and horizon-conditioned output heads.

### Notebook-45 transition-gated MoE

Notebook 45 models the endpoint skill distribution as:

```text
p(S[t+h]) = (1 - q_h) * p_current + q_h * p_destination,h
```

where:

- `p_current` is the network's estimate of the current target skill;
- `q_h` is the predicted probability that the endpoint skill at horizon `h` differs from the current skill;
- `p_destination,h` is a horizon-conditioned distribution over changed destination skills.

There is deliberately no separate trainable “persistent skill expert.” Persistence means retaining the same skill, so its distribution is the learned current-skill posterior. A current-skill estimator is still necessary because the true current target skill is not assumed to be available at inference.

The notebook-45 model contains approximately 842,338 trainable parameters. Merely widening it is not the preferred next step because train-to-held-out gaps already show capacity-driven overfitting.

Relevant implementation files include:

- `bvr_behavior_prediction/forecasting/joint_forecasting.py`;
- `bvr_behavior_prediction/forecasting/joint_forecasting_gnn.py`;
- `bvr_behavior_prediction/forecasting/transition_forecasting.py`;
- `bvr_behavior_prediction/forecasting/spherical_transition_forecasting.py`;
- `bvr_behavior_prediction/forecasting/absolute_bearing_transition_forecasting.py`;
- `bvr_behavior_prediction/forecasting/skill_only_forecasting_gnn.py`;
- `bvr_behavior_prediction/forecasting/transition_gated_skill_forecasting_gnn.py`;
- `scripts/generate_rare_skill_forecasting_corpus.py`;
- `tests/test_transition_forecasting.py`.

## Objectives and metrics

### Joint models

The joint motion/skill objectives combine terms such as:

```text
L_total = w_motion * L_motion
        + w_skill  * L_skill
        + w_intent * L_intent
        + w_gate   * L_gate
```

The exact active terms vary by notebook. Notebook 36 made `w_motion` and `w_skill` easy to tune, with `w_skill = 1.5 * w_motion` as the starting default.

`L_motion` is Smooth-L1/Huber loss on normalised trajectory targets. The displayed `train motion` diagnostic is this training loss, not trajectory RMSE. Huber loss is quadratic for residuals whose magnitude is within `delta` and linear outside it, reducing sensitivity to outliers compared with mean squared error. Smooth-L1 is a scaled Huber form; the discussed implementation uses `beta`/`delta = 1.0` in normalised target units.

`L_skill` is a hierarchical classification loss that can include leaf-skill, family, and direction components, class weighting, and label smoothing. `L_intent` supervises the intent category. The intent weighting is configurable in the transition-aware notebooks.

Notebook 44 multiplies the per-example skill loss when the endpoint skill differs from the current skill:

```text
w_i = 1 + (lambda_change - 1) * z_i
L = sum_i(w_i * loss_i) / sum_i(w_i)
```

where `z_i = 1` for a changed endpoint and 0 otherwise. Its default `lambda_change` was 2.5.

### Notebook-45 loss

The notebook-45 starting objective was:

```text
L = L_mixture
  + 0.50 * L_current
  + 0.50 * L_destination
  + 0.25 * L_intent
  + 0.75 * L_gate
```

It also uses a changed-example multiplier of 1.5.

`L_gate` is binary cross-entropy between the horizon gate logits and an endpoint-change label:

```text
z_h = 1  if skill at t+h differs from the current skill
      0  otherwise
```

This label means “different at the endpoint,” not “any temporary transition occurred inside the forecast interval.” Missing labels are excluded. Each horizon can be weighted independently:

```text
L_gate = sum_h(alpha_h * mean_gate_loss_h) / sum_h(alpha_h)
```

The default horizon weights are all 1.0. Environment controls are:

```text
BVR_SKILL_MOE_GATE_HORIZON_WEIGHT_1S
BVR_SKILL_MOE_GATE_HORIZON_WEIGHT_2S
BVR_SKILL_MOE_GATE_HORIZON_WEIGHT_5S
```

Other model/loss/sampler constants in notebook 45 are exposed near the configuration cell, including the changed-skill multiplier, current/destination/intent/gate loss weights, and natural/priority sampler weights. Future edits should preserve that single, easily discoverable configuration surface.

Checkpoint selection in notebook 45 uses the validation composite:

```text
0.45 * overall_macro_f1
+ 0.30 * transition_macro_f1
+ 0.25 * rare_skill_macro_f1
```

### Metric definitions

| Metric | Meaning in this work |
|---|---|
| `accuracy` | Fraction of examples for which the exact leaf skill is predicted correctly. |
| `macro_f1` | Unweighted mean of the per-class F1 scores; each skill class contributes equally, irrespective of frequency. |
| `family_accuracy` | Fraction for which the predicted skill belongs to the correct higher-level skill family. |
| `direction_accuracy` | Fraction for which the left/right direction is correct among skills for which a directional comparison is defined. |
| `intent_accuracy` | Fraction for which the predicted intent category is correct. |
| `hierarchical_credit` | Partial-credit score that rewards correct family and/or direction even when the exact leaf skill is wrong. |

“Ablate” means deliberately remove, disable, or replace one component while holding the rest of the experiment fixed. An “ablation” is the controlled comparison used to measure that component's contribution.

“Ruff” refers to the Python linter/formatter/static checker used for code quality; it is not part of the forecasting model.

## Results: notebooks 43–45

### Held-out test comparison

| Notebook | Overall macro-F1 | Transition macro-F1 | Persistent macro-F1 | Interpretation |
|---|---:|---:|---:|---|
| 43 | 0.4707 | 0.2308 | 0.5012 | Best overall of the three, but weak on changed endpoints. |
| 44 | 0.4399 | 0.2450 | 0.4622 | Transition upweighting gave a small transition gain but caused a larger persistent/overall loss. |
| 45 | 0.4645 | 0.2609 | 0.4902 | Best transition result and recovered most persistent performance, but remains slightly below notebook 43 overall. |

Notebook 43 selected epoch 22 and early-stopped at epoch 42. Its test results by horizon were:

| Horizon | NLL | Accuracy | Macro-F1 |
|---|---:|---:|---:|
| +1 s | 1.2415 | 0.6079 | 0.4861 |
| +2 s | 1.2609 | 0.6002 | 0.4746 |
| +5 s | 1.3115 | 0.5787 | 0.4514 |
| Mean | 1.2713 | 0.5956 | 0.4707 |

Notebook 44 selected epoch 14 and early-stopped at epoch 38. Its test results were:

| Horizon | NLL | Accuracy | Macro-F1 |
|---|---:|---:|---:|
| +1 s | 1.3049 | 0.5792 | 0.4579 |
| +2 s | 1.3253 | 0.5689 | 0.4454 |
| +5 s | 1.3901 | 0.5385 | 0.4165 |
| Mean | 1.3401 | 0.5622 | 0.4399 |

The notebook-44 result argues against simply increasing the transition-example multiplier beyond 2.5. It bought about 0.014 transition macro-F1 at a cost of about 0.039 persistent macro-F1 relative to notebook 43.

### Notebook-45 train/validation/test behaviour

Notebook 45 selected epoch 74 and stopped at epoch 94.

| Metric (mean over horizons) | Train | Validation | Test |
|---|---:|---:|---:|
| Accuracy | 0.6861 | 0.5914 | 0.5946 |
| Overall macro-F1 | 0.6073 | 0.4627 | 0.4645 |
| NLL | 0.9188 | 1.3359 | 1.3232 |
| Persistent macro-F1 | 0.6291 | 0.4889 | 0.4902 |
| Transition macro-F1 | 0.4519 | 0.2599 | 0.2609 |
| Rare-skill macro-F1 | 0.5428 | 0.3608 | 0.3573 |

Rare-skill test precision was approximately 0.2582 and recall 0.6113. The model therefore tends to over-promote rare skills: recall is relatively high, but many rare predictions are false positives.

Gate performance remains a major limitation:

- mean gate F1: train 0.1107, validation 0.1033, test 0.1034;
- test gate F1 by horizon: +1 s 0.0001, +2 s 0.0098, +5 s 0.3003;
- endpoint transition rate: +1 s 0.0459, +2 s 0.0827, +5 s 0.1721.

Validation and test agree closely, so notebook 45's improvement does generalise from validation to the current test set. The remaining issue is train-to-held-out overfitting, especially for transition destinations and rare skills. The current test set has also influenced repeated design decisions and should no longer be treated as a pristine final blind evaluation set.

## Diagnosed faults and implemented fixes

### Receipt/file polling

The original data check raised immediately if the prepared file was absent. It was changed to poll at a configurable interval and stop after a configurable timeout. Defaults are one-minute retries and a 24-hour upper limit. Finding the file exits the wait loop and continues the existing preparation/training workflow; it does not terminate the notebook.

### Notebook-38 diagnostic output

Per-epoch diagnostics were not appearing during notebook execution. The training output path was changed so epoch summaries flush/display reliably in the notebook rather than being hidden or only emitted after completion.

### Notebook-45 index dtype failure

`current_target_skills` was stored as `int16`, but PyTorch class/index mapping operations require `torch.long` (`int64`). The notebook/module now explicitly materialises the relevant index tensors as `int64`. The current auxiliary loss was also hardened for optional handedness weights.

### Notebook-45 gate horizon weights

The gate loss originally averaged horizons equally. Independent, normalised +1 s/+2 s/+5 s weights were added through the environment variables listed above, while preserving equal weighting by default.

## Efficiency work already considered

Training notebooks were reviewed to make better use of a GPU with approximately 1.6 times spare VRAM. The main opportunities were larger effective batches, more efficient data transfer/loading, reduced Python work inside the epoch, vectorised metric accumulation, and avoiding repeated tensor/materialisation work. The likely epoch-time improvement was estimated as material but hardware/data-loader dependent rather than guaranteed; notebook 36 is the main efficiency-oriented joint implementation.

Any future benchmark should report:

- samples per second and wall-clock time per epoch;
- peak allocated/reserved VRAM;
- data-loader wait/utilisation;
- numerical agreement and held-out score at a fixed number of optimiser updates.

Increasing batch size alone changes the number of optimiser steps per epoch, so comparisons should distinguish speed per epoch from speed to a matched validation score.

## Recommended next experiments

The preferred order is data/sampling correction, calibration/loss ablations, then a more structured transition architecture. Do not start by making the current network wider.

### 1. Use more of the existing training flights

Prepare all eligible training origins, or randomise the non-overlapping origin phase and aircraft perspective every epoch. This increases the variety of observed contexts without changing the physical-flight split. If dense origins are used, apply group-aware weighting so long flights do not dominate.

Report confidence intervals or bootstrap results at the physical-flight/group level, and run at least 3–5 random seeds. Highly overlapping windows are not independent observations.

### 2. Add targeted independent data

If generating a larger corpus, target rare **current-skill → destination-skill** transitions and vary pilots, initial conditions, threat geometry, and scenario conditions. Aim for several hundred independent physical flights for important rare transitions where practical. Broad random expansion will mostly produce additional common persistent examples and offers less value per simulation.

Reserve a new blind test split before tuning on the expanded corpus.

### 3. Rebalance and calibrate more carefully

Recommended ablations include:

- reduce the changed-example multiplier to approximately 1.25–1.5 rather than increasing it beyond 2.5;
- lower the effective-number class-weight cap from 3 toward 1.5–2;
- compare deferred reweighting or classifier re-training (cRT) after learning the representation;
- compare Balanced Softmax or post-hoc logit adjustment with static inverse-frequency weights;
- calibrate gate logits using a validation-fitted temperature and/or bias because `q_h` directly mixes the experts;
- compare positive-class weighting, asymmetric focal loss, or a soft-F1 auxiliary for the gate;
- regularise or reduce the destination expert more strongly than the shared representation.

Increasing `L_gate` or a horizon weight alone is unlikely to solve transition prediction. The within-horizon positive/negative imbalance and probability calibration must also be addressed. Each change should be ablated separately and assessed with overall, persistent, transition, rare, and per-horizon metrics.

L1/L2 regularisation is reasonable but not the primary remedy. The skill-only models already use substantial dropout and AdamW weight decay (approximately 0.03), plus label smoothing. Stronger global shrinkage could underfit common structure before it fixes rare transition destinations.

### 4. Improve transition labels

The current endpoint-change target discards important timing information. Add labels for:

- whether a first transition occurs before each horizon;
- time to first transition (possibly censored/survival-style);
- the first destination skill;
- optionally the final endpoint skill when multiple changes occur.

This avoids treating a temporary change followed by a return as simple persistence and gives the gate a more coherent event-prediction task.

### 5. Try a structured, current-conditioned transition model

A promising alternative to the generic destination expert is:

```text
P(S[t+h] = j)
  = sum_i P(S[t] = i)
      * [(1 - q_h(i)) * 1(i = j) + q_h(i) * R_h(i, j)]
```

Here `R_h(i,j)` is a current-skill-conditioned destination transition distribution, preferably low-rank or sparsity-masked by plausible transitions. Advantages:

- explicitly represents persistence versus change;
- uses the current skill to restrict plausible destinations;
- shares statistical strength across related transitions;
- is interpretable as a horizon-dependent transition matrix;
- can combine naturally with time-to-event or semi-Markov supervision.

Disadvantages:

- more implementation and masking complexity;
- incorrect transition constraints can prevent novel behaviour;
- rare transition pairs remain data-limited;
- probability calibration and latent-current-skill error can propagate through the matrix.

This is more promising than simply increasing the transition-head loss weight.

### 6. Consider longer history

The skill-only corpus currently supplies about 2 seconds of causal history. Some tactical transitions require longer intent development. Compare 5–10-second histories using the same group splits, while controlling model capacity and optimiser updates. A longer history may improve the gate more than extra width.

## Operational notes for future chats

1. Work on branch `forecasting_ed_261104` unless the user explicitly changes scope.
2. The repository's normal remote fetch configuration may only fetch `main`. To refresh this branch explicitly, use:

   ```bash
   git fetch origin +refs/heads/forecasting_ed_261104:refs/remotes/origin/forecasting_ed_261104
   git merge --ff-only origin/forecasting_ed_261104
   ```

3. Preserve executed notebook outputs when the user asks to inspect final results. For source changes, prefer changing the smallest relevant cells/module and re-running focused tests before a full GPU notebook execution.
4. Keep configuration values close together and expose important experiment weights through clear constants/environment variables.
5. Split and evaluate by physical flight/scenario group. Never randomly split overlapping windows.
6. Report persistent and transition subsets separately; overall macro-F1 can hide a transition regression.
7. Before declaring improvement, compare multiple seeds and a new blind test set, not only individual-window metrics on the repeatedly examined test corpus.

## Key commits from the latest phase

- `033143b`: notebook-44 transition-weighted skill-only outputs.
- `73c8e56`: initial notebook-45 transition-gated MoE and implementation module.
- `f90b24c`: notebook-45 index-dtype fix and configurable horizon gate weights.
- `3a78318`: executed notebook-45 results used in this handover.

This handover records the state at the reference commit above. Future changes should append a dated update or replace the reference commit and results tables so that the document remains an accurate entry point.

## Destination-focused transition corpus and fine-tuning (2026-12-14)

Notebook 52, `52_generate_destination_transition_window_corpus.ipynb`, generates new
randomised one-versus-one flights from the notebook-32 pilot population. Its default hard
bounds are 20,000 attempted physical flights and 12 wall-clock hours; both are exposed in
one configuration cell and through environment variables, but the collector rejects values
above those hard ceilings. Flights may run for at most 300 simulated seconds. A five-minute
reserve is retained for final compaction and manifest writing.

The collector does not persist complete observations or tracks. Each worker retains a
20-frame ring buffer and at most five seconds of unresolved candidate origins. A candidate
survives only when the exact destination skill at +1 s, +2 s, or +5 s differs from the
target's skill at the origin, matching the existing endpoint-transition definition. Accepted
windows are converted immediately to the notebook-51 absolute-bearing/log-range/log-speed/
linear-altitude feature contract, written as per-flight shards, then streamed into compact
mmap-friendly arrays. The temporary shards are removed after successful finalisation.

Notebook 53, `53_finetune_destination_expert_transition_corpus.ipynb`, starts from the
selected notebook-51 checkpoint. It adds a destination-only causal temporal adapter while
retaining notebook 51's gate-specific adapter. The graph encoder, shared TCN, current-skill
branch, gate branch, intent branch, and horizon embeddings are frozen. The destination
adapter, destination-specific horizon fusion, and destination family/direction heads are
trainable. A zero-initialised residual projection and copied horizon fusion make epoch zero
function-preserving, so checkpoint selection can retain the original notebook-51 behaviour.

Fine-tuning has a targeted-only warm-up followed by mixed targeted/natural-transition
minibatches. Only changed endpoints contribute to the destination loss. Class and
handedness weights remain those fitted on the natural training data. L2-SP constrains the
trainable parameters toward their notebook-51 initial values. Selection uses natural
validation transition macro-F1 plus rare-skill macro-F1; only the final evaluation opens the
natural test split. Important draw ratios, horizon weights, stage lengths, adapter dimensions,
regularisation, and selection weights are exposed in the notebook configuration cell.
