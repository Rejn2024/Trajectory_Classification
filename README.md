# BVR behaviour prediction

**RL and forecasting handover:**
[Dataset locations, frozen pilots and generation commands](docs/rl_forecasting_handover.md).
Explains which artifacts are available through Git LFS, which remain local,
and how to rebuild the raw corpora and prepared forecasting datasets.

**Latest presentation — 22-slide skills forecasting revision:**
[Download the revision PDF](https://github.com/Rejn2024/Trajectory_Classification/raw/refs/heads/main/docs/presentations/skills_forecasting_revision/skills_forecasting_revision.pdf)
· [Slide map and offline deck](docs/presentations/skills_forecasting_revision/README.md)
· [Slide-by-slide study guide](docs/presentations/skills_forecasting_revision/study_guide.md).
Four main model milestones, architecture diagrams, learning curves, metrics and
one revision question per slide. This is the main study sequence through v5.

**Latest experiment — Transformer challenge (v5):**
[Download the six-page PDF](https://github.com/Rejn2024/Trajectory_Classification/raw/refs/heads/main/docs/experiments/skill_forecasting_v5_transformers/skill_forecasting_v5_transformers.pdf)
· [Results and complete evidence](docs/experiments/skill_forecasting_v5_transformers/README.md).

**Historical detailed edition — 41-slide skills catalogue comparison:**
[Download the full PDF](https://github.com/Rejn2024/Trajectory_Classification/raw/refs/heads/main/docs/presentations/skills_catalogue/skills_catalogue.pdf)
· [View the PDF on GitHub](https://github.com/Rejn2024/Trajectory_Classification/blob/main/docs/presentations/skills_catalogue/skills_catalogue.pdf).
The forecasting work and presentations are integrated into `main`.

An implementation of the revised project plan for target-centric F-16 manoeuvre
recognition, tactical-transition forecasting, and BVR Sim native-action forecasting.

The package keeps observable features separate from privileged labels, groups splits
by episode, and exposes the simulator through a small adapter. BVR Sim itself is an
external dependency and must be pinned to commit
`db4f95657c081d120442022a339bed62d340c93b`.

```bash
python -m pip install -e '.[ml,dev]'
pytest
bvr-build-dataset --help
```

The lightweight tactical skill catalogue is included in this installation and
can be imported without installing the full simulator runtime or native backend:

```python
from bvr_sim.agents.skill_manager import SkillManager
```

See `configs/` for the initial F-16 experiment and `examples/train_pipeline.py` for
an end-to-end training skeleton.

## Trained pilot skill forecasting

Start with the [22-slide revision presentation](docs/presentations/skills_forecasting_revision/README.md)
to understand the forecasting task, inputs, MLP/TCN/Transformer architectures,
grouped training and evaluation, and results by horizon, pilot and skill. The
numbered study guide and revision questions support a slide-by-slide discussion.
The full earlier decks and experiment reports below are preserved as references.

[Transformer challenge (v5)](docs/experiments/skill_forecasting_v5_transformers/README.md)
tests pooled, temporal and patch attention plus an explicitly labelled hybrid
against the retained fifteen-model v4 ensemble. The separate PDF reports the
frozen Transformer-only challenger first, with any incumbent blend shown
separately. See the [experiment guide](docs/skill_forecasting_transformer_experiments.md)
for architecture, grouped selection and interpretation of learning curves.
The six-Transformer challenger scores **65.88%** mean validation accuracy versus
**66.19%** for v4; the frozen blend scores **66.26%**. Both difference intervals
cross zero. The Transformer-only ensemble improves probability quality with fewer parameters,
but this study establishes no accuracy improvement or equivalence.

[Architecture experiment supplement (v4)](docs/experiments/skill_forecasting_v4/README.md)
compares the new sequence-model search directly with the retained twelve-model
ensemble, with a separate
[five-page PDF](https://github.com/Rejn2024/Trajectory_Classification/raw/refs/heads/main/docs/experiments/skill_forecasting_v4/skill_forecasting_v4.pdf),
complete candidate results, pilot and skill metrics, uncertainty and training cost.

[Detailed skills catalogue comparison](docs/presentations/skills_catalogue/README.md)
provides 41 slides and full tables comparing the original frequency, GRU and
transformer experiments with the improved ensemble: accuracy, class-level F1,
probability quality, corrections/regressions and development trade-offs.

[Forecasting insights slides](docs/presentations/forecasting_insights/README.md)
summarize motion and skill results from tactical observer B01's view of the ten
trained pilots. The standalone PDF and HTML include accuracy improvements,
per-pilot comparisons, uncertainty intervals and the limits of the evidence.

[Notebook 10](notebooks/10_skill_forecasting_improvements.ipynb) reports the
subsequent improvement study: causal encounter geometry, longer observation
histories, training-only grouped model selection and fixed model averaging.
See the [improvement guide](docs/skill_forecasting_improvements.md).

[Notebook 09](notebooks/09_skill_forecasting.ipynb) forecasts the trained pilot's
selected catalogue labels at **+1, +2 and +5 seconds** from tactical observer B01's
history. It preserves grouped scenario splits and the reserved test set, and
reports class support, frequency baselines and GRU/transformer validation metrics.
See the [skill-forecasting guide](docs/skill_forecasting.md). Catalogue selections
need not represent physically distinct manoeuvres.

## Trained pilot motion forecasting

[Notebook 08](notebooks/08_motion_forecasting.ipynb) reports position and velocity
forecasts at **1, 2 and 5 seconds** from the scripted tactical aircraft's perspective.
The first experiment compares a transformer and GRU with two kinematic baselines,
using complete matched scenario groups for partitioning and a reserved final test.
See the [forecasting guide](docs/motion_forecasting.md) for results, architecture,
data preparation, training commands and checkpoint inference.

## Sharing training results and flight datasets

Publish selected model checkpoints, training results, and flight corpora under
`shared/` using Git LFS. Large files are tracked by `.gitattributes`; small manifests
and configuration stay readable in Git. See the [sharing guide](shared/README.md)
for setup on each developer's machine, publishing and downloading, dataset layout,
and recording the exact trained agent behind a corpus.

The first [published notebook 05 population](shared/models/notebook05-combat-20261006T140858_362365Z/README.md)
contains 10 selected pilots from the 150-epoch, 75-scenario training run, with
configurations, validation results, and complete epoch metrics (5.68 MiB in Git LFS).

## Reinforcement-learning 1-v-1 pilot

For the **branch presentation**, open the
[offline slide deck and technical report](docs/presentations/README.md).
The PDF and self-contained HTML work without Jupyter, Python, model downloads or
Git LFS. The simple-opponent results use the same 100 development cases per pilot:

| Population | Elimination | Survival | Clean win |
| --- | --- | --- | --- |
| Original | 59.8% | 57.6% | 28.2% |
| Reduced learning rate | 60.8% | 66.5% | 36.8% |
| Reduced LR + selected-skill probabilities | 72.2% | 68.8% | 50.0% |
| Separate parameter heads, not retained | 65.4% | 68.3% | 42.5% |

Lowering the learning rate mainly improved survival; the selected-skill correction
then improved eliminations. Clean wins require both a confirmed elimination and own
survival in the same flight. The separate rates show the balance between the two.

All ten tactical adaptations then finished. On matched historical confirmation cases,
eliminations improved **41.8% → 48.6%**, survival **75.1% → 83.8%**, and clean wins
**32.7% → 38.6%**. The presentation includes recorded training and validation curves;
previously inspected confirmation suites
are supplementary evidence. Untouched final testing is reserved until experimental
choices are frozen.

Start with the [pilot experiment index](docs/pilot_experiments.md) to find the preserved
populations, the current controlled experiment, reports and the local artifact archive.

Two notebooks train independent populations, each with its own models and checkpoints:

- [`05_train_multiple_pilots.ipynb`](notebooks/05_train_multiple_pilots.ipynb) uses the
  original combat-event formula with coefficients sampled uniformly from editable
  ranges. Defaults: 10 pilots, **150 epochs per pilot**, fresh training scenarios,
  and a shared final test prioritising elimination while surviving. The
  [previous run's figures](notebooks/results/20261006_notebook05.ipynb) are preserved.
- [`06_train_multiple_pilots.ipynb`](notebooks/06_train_multiple_pilots.ipynb) preserves
  the hybrid evade/pursue/eliminate experiment and shared lock/launch/support guidance.
  Defaults: 10 pilots, 80 epochs per pilot.

Both support arbitrary population sizes and editable reward factories, matched seeds,
persistent simulator processes, an 80% CPU worker budget, and CUDA-graph PPO updates.
They use separate output folders and MLflow experiments. Each has a common benchmark
within its population; benchmark formulas differ between notebooks.
See the [multi-pilot training guide](docs/multi_pilot_training.md) for configuration,
custom rewards, and loading saved pilots.

Use [`05_compare_population_runs.ipynb`](notebooks/05_compare_population_runs.ipynb)
to compare a named PPO experiment with its recorded baseline using notebook 05's
tables and plots. **Run All reads saved results only**; it can refresh partial learning
curves during training and the complete evaluations afterward without starting training.
See the [experiment workflow](docs/multi_pilot_training.md#matched-ppo-experiments)
for launching a new experiment and choosing its report directory.

Use [`07_tactical_adaptation.ipynb`](notebooks/07_tactical_adaptation.ipynb) for the
completed tactical-opponent evaluation and fine-tuning run. **Run All reads saved
results only.** It shows starting tactical outcomes, all 150 additional
epochs per pilot, and comparisons against the same tactical opponent. Original
selected-skill checkpoints and reward profiles are preserved.

`bvr_behavior_prediction.rl` contains a PPO training path for a **blue-controlled**
pilot against the simulator's simple baseline opponent. The hybrid policy chooses among
all 33 `SkillManager` skills and predicts the bounded numeric parameters of the chosen
skill. A transformer processes a rolling two-second, 10 Hz history containing the normal
flight observations plus separate normalized kinetic- and potential-energy estimates for
blue and red. `PilotTrainingConfig` centralizes that sampling/history setup, the one-second
planning horizon, 90-second episode default, number of randomized geometries per epoch,
checkpoint cadence, and total epochs. Training writes JSONL diagnostics, MLflow
parameters/metrics, the improving best checkpoint, and seeded ACMI demonstration
directories. Supply
`PPOTrainer` with a `BluePilotEnvironment` factory backed by JSBSim; its narrow backend
contract is documented in `bvr_behavior_prediction/rl/environment.py`.

Training throughput is improved without reducing training scenario or epoch counts:
independent simulators advance concurrently, policy inference is batched and uses PyTorch
inference mode, skill contracts are cached instead of reparsed on every action, and CUDA
updates use mixed precision, fused Adam, and TF32 matrix multiplication. Full deterministic
evaluation runs on the first, last, and every fifth epoch by default (configure
`evaluation_interval=1` to restore every-epoch evaluation). If rollout, update, and
evaluation take `R`, `U`, and `E` seconds, respectively, this cadence estimates steady-state
acceleration as `(R + U + E) / (R + U + E / evaluation_interval)`. For similarly sized
training and evaluation batches where simulation dominates, the default approaches
`2 / 1.2 = 1.67x`; the measured phase times and `estimated_epoch_speedup` are written to
the per-epoch JSONL/MLflow diagnostics rather than attributing a hardware-independent
number to mixed precision. The multi-pilot notebook uses persistent CPU processes for
simulation, avoiding the Python interpreter lock in CPU-heavy flight control code.
The diagnostics separate policy time, simulator wall time, and actual worker CPU time;
`simulator_effective_cores` reports worker CPU seconds divided by simulator wall seconds.
Summed worker elapsed times include waiting and must not be interpreted as speedup.
PPO updates shuffle each training tensor once per update pass and then use
zero-copy contiguous minibatch views; the mean loss is transferred to the CPU only once,
eliminating five GPU gathers and one device synchronization per minibatch.

For a comparison of downloadable 1-v-1 policy resources, the bundled JSBSim PPO
training path, and a concrete plan for producing classifier-compatible RL trajectories,
see [`docs/jsbsim_1v1_ai_options.md`](docs/jsbsim_1v1_ai_options.md).

The executable notebook
[`notebooks/01_generate_smoke_dataset.ipynb`](notebooks/01_generate_smoke_dataset.ipynb)
walks through the first dataset milestone with a deterministic local dynamics stub. It
samples controlled scenarios, runs scripted policies through the same adapter used for
BVR Sim, writes the canonical Parquet layout, and performs schema and leakage checks.
The notebook marks the single environment-factory seam that must be replaced to run
the workflow against a pinned BVR Sim checkout.

## Joint trajectory and skill forecasting

[`36_train_joint_motion_skill_efficient_six_tcns.ipynb`](notebooks/36_train_joint_motion_skill_efficient_six_tcns.ipynb)
trains the six-TCN model introduced in notebook 35 with separately adjustable motion
and skill-branch loss weights (defaults 1.0 and 1.5). It reduces average epoch time by
evaluating every fifth epoch, using larger mixed-precision evaluation batches, and using
fused AdamW on CUDA. The notebook records a timing-based speedup estimate and documents
prioritized experiments for improving skill-transition prediction, rare-skill performance,
long-horizon context, and calibration.

[`37_prepare_transition_aware_joint_forecasting.ipynb`](notebooks/37_prepare_transition_aware_joint_forecasting.ipynb)
derives exact opponent-skill transition targets and training-only rare/transition priority
scores over notebook-33 data. [`38_train_transition_aware_mixed_six_tcns.ipynb`](notebooks/38_train_transition_aware_mixed_six_tcns.ipynb)
adds one auxiliary transition head to each skill TCN and trains with configurable mixed
natural/priority minibatches. The natural-to-priority draw ratio and auxiliary intent-loss
weight are direct notebook/environment parameters. Test and validation evaluation retain
their original natural distributions. With approximately 1.6x available VRAM, notebook 38
defaults to a 400-example training batch and 1,600-example evaluation batch, accumulates
loss diagnostics on-device, and omits the redundant scheduled training-split inference
pass. The notebook documents an estimated 15-35% average epoch-time reduction and the
controls for restoring the prior behavior.

[`39_prepare_heading_relative_spherical_transition_forecasting.ipynb`](notebooks/39_prepare_heading_relative_spherical_transition_forecasting.ipynb)
materializes every notebook-37 policy frame using magnitude plus sine/cosine
observer-heading-relative azimuth and elevation for target and missile relative geometry. It
preserves checksum-linked splits, labels, priority scores, and Cartesian physical truth.
[`40_train_heading_relative_spherical_transition_six_tcns.ipynb`](notebooks/40_train_heading_relative_spherical_transition_six_tcns.ipynb)
then trains a checkpoint-isolated coordinate ablation of notebook 38 exclusively from those
prepared spherical inputs. Every input and directed graph-edge angle uses the observer
aircraft's horizontal velocity heading as its single reference. Cartesian states are
reconstructed only for exact closing-speed, closest-approach, energy, and trajectory metrics,
which remain directly comparable with notebook 38.

[`41_prepare_absolute_bearing_log_range_transition_forecasting.ipynb`](notebooks/41_prepare_absolute_bearing_log_range_transition_forecasting.ipynb)
prepares a second isolated coordinate experiment from notebook 37. Position and velocity
directions use absolute north bearings with sine/cosine encoding; nonnegative range and speed
magnitudes use invertible `log1p(value / physical_scale)` transforms. Opponent and missile
altitudes are retained explicitly with linear 10,000 m scaling. The resulting policy frame has
152 features. [`42_train_absolute_bearing_log_range_six_tcns.ipynb`](notebooks/42_train_absolute_bearing_log_range_six_tcns.ipynb)
trains the six-TCN transition-aware network with 72-channel graph nodes and a 128-channel frame
projection. Its documentation describes both causal convolutions in each residual TCN block,
the dilation schedule, and the resulting receptive field.

## F-16 scripted-manoeuvre video

The runnable [`f16_scripted_manoeuvre_video.ipynb`](notebooks/f16_scripted_manoeuvre_video.ipynb)
uses JSBSim to fly a scripted F-16 demonstration and export an MP4 or GIF. See the
[setup, BVR Sim integration, validation, and troubleshooting guide](docs/f16_video_guide.md)
before running it.

To inspect a generated ACMI replay and turn it into a shareable presentation, follow the
step-by-step [Tacview visualisation and video-recording guide](docs/tacview_video_guide.md).
