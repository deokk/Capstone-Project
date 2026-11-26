# AI-Based Transmit Power Control for Multi-Router IoT Networks

This graduation project studies AI-based transmit power control in a multi-router IoT network.

## System Model

- There are `K` routers and `K` IoT devices.
- Router `k` communicates with device `k`.
- `H[k, m]` is the channel gain from router `m` to device `k`.
- `H` is already a power gain/pathloss-scale value, not an amplitude (so it is
  used directly in SINR/capacity and is **not** squared).
- SINR:

```text
SINR_k = P_k * H[k,k] / (N + sum_{m != k} P_m * H[k,m])
```

- Sum capacity:

```text
C_sum = sum_k log2(1 + SINR_k)
```

## Files

- `experiment_config.py`: Single source of truth for network, power, noise, seed, and artifact paths.
- `communication.py`: Shared SINR and capacity calculations used by all Python methods.
- `fullsearch.py`: Exhaustive search over every discrete power vector, for any number of
  routers. Scores a block of channels against a cache-sized slice of candidates at a time,
  which is what makes the search parallelise at larger `K`.
- `decoding.py`: Turns model scores into one power vector, by independent argmax or by
  checking the real capacity of the top N scoring vectors. The top-N search uses a heap,
  so its cost grows with N and K rather than with `5^K`.
- `artifact_metadata.py`: Prevents data, models, and results from incompatible runs from being mixed.
- `training_utils.py`: Selects CPU/CUDA, seeds training, and records the runtime/GPU used.
- `PROJECT_PROGRESS.md`: Living record of experiment settings, results, decisions, and next tasks.
- `01_generate_H.py`: Generates random 2D router/device positions and distance-based channel gain matrices.
- `02_fullsearch_power.py`: Python full search that creates optimal power labels (vectorized). Equivalent to `fullsearch_power.m`; use either one.
- `fullsearch_power.m`: MATLAB full search that creates the same optimal power labels.
- `03_train_dnn.py`: Trains a PyTorch DNN to classify one power candidate per router (supervised).
- `04_train_unsupervised_dnn.py`: Trains a PyTorch DNN by directly maximizing sum capacity (no labels).
- `05_train_dqn.py`: Trains a one-step DQN (contextual bandit) to select one complete power-vector action.
- `05b_train_branching_dqn.py`: Same one-step setting, but each router gets its own Q-head, so the output is `K x 5` instead of `5^K`.
- `06_compare_methods.py`: Summarizes full-search, both DNNs, all three DQN variants,
  sequential greedy, best-of-100 random, random, and all-max. Every learned method is reported twice: as the training script
  decoded it (independent argmax) and under top-N decoding.
- `07_ber_simulation.py`: BPSK bit-error-rate simulation for each method's chosen power vector.
- `08_shannon_throughput.py`: Ideal-code Shannon throughput for each method's chosen power vector.
- `09_generate_figures.py`: Generates all presentation figures with Python/Matplotlib.
- `10_export_dashboard_data.py`: Exports validated result files to the static dashboard.
- `11_energy_analysis.py`: Compares transmit-power cost and energy efficiency across methods.
- `12_scalability_benchmark.py`: Measures full-search and DNN decision time as `K` grows.
- `15_batch_size_comparison.py`: Compares supervised DNN training batch sizes under both
  decoding rules, which is how the project settled on 128 for every method.
- `16_interference_sweep.py`: Regenerates, relabels and retrains at several device-to-router
  pairing radii, to show how the decoding loss depends on how interference-limited the
  network is.
- `17_generate_variable_k.py`: Builds one dataset per router count, labelling in parallel.
  Above `--full-label-max-k` only the test split is labelled, since exhaustive search costs
  `5^K` per sample and unsupervised training needs no labels.
- `figure_style.py`: Korean font selection shared by the figure scripts.
- `21_export_web_model.py`: Writes the model structure, normalisation scalars and
  PyTorch-recorded test vectors to `web/model.json`, and the float32 weights to
  `web/model.weights.bin`. Both are small enough to live in the repository, so the
  simulator runs from a clone without PyTorch.
- `web/power-control.js`: Hand-written port of the model, the top-N decoder and the
  channel maths, with no runtime dependency.
- `web/baselines.js`: Full search, local search, all-max and random in the browser, so the
  simulator compares the model against the same references the Python analyses use.
- `web/simulator.html`, `web/simulator.js`: Drag routers and devices and watch every method
  re-decide. Full search drops out above eight routers, which is the point.
- `web/verify.html`: Replays the recorded test vectors in a browser and checks that the
  port picks the same power vectors PyTorch did, and that the baselines agree too.
- `13_topn_decoding.py`: Measures how much each method loses to independent per-router
  argmax, by re-ranking the top N complete power vectors with their real sum capacity.
- `26_placement_robustness.py`: Evaluates the GNN and the classical heuristics
  (`heuristics.py`) on five router placement patterns (`placement.py`) at K = 6.
- `27_unsupervised_rounding.py`: Compares decodings for the unsupervised DNN (argmax,
  expected-power rounding, top-N, sampling) to see how much of its rounding loss
  disappears without retraining.
- `28_seed_tables.py`: Aggregates the per-seed interference sweep and placement
  robustness runs into mean ± std tables.
- `14_constant_sensitivity.py`: Measures how much each experiment constant actually
  changes the result, so the recorded choices rest on measurement rather than hindsight.
- `run_server_experiments.py`: Runs isolated single- or multi-seed training jobs on a server.
- `validate_experiment.py`: Cross-checks channel data, labels, checkpoints, capacities, and result metadata.
- `visualize_network.m`: Creates MATLAB figures for presentation slides.
- `data/`: Generated `.dat` files (H, positions, full-search labels).
- `results/`: Output directory created by the training/analysis scripts.

## Generated Data

Run:

```bash
python 01_generate_H.py
```

The script creates:

- `data/H_train.dat`
- `data/H_test.dat`
- `data/positions_train.dat`
- `data/positions_test.dat`

Each row in `H_train.dat` and `H_test.dat` is one flattened `K x K` channel gain matrix
(row-major: `H11 H12 ... H1K H21 ... HKK`).

Each row in `positions_train.dat` and `positions_test.dat` stores the matching positions for one sample:

```text
router_0_x router_0_y ... router_K-1_x router_K-1_y device_0_x device_0_y ... device_K-1_x device_K-1_y
```

## Environment Setup

Create the project-local environment and install the recorded dependencies:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

Run the automated communication-equation and metadata tests:

```bash
python -m pytest
```

On the H100 server, do not reuse the shared `venv-vllm` environment. Create a
project-specific environment and install the CUDA 12.4 build of the pinned
PyTorch 2.5.1 release before the remaining requirements:

```bash
python3 -m venv .venv-capstone
source .venv-capstone/bin/activate
python -m pip install --upgrade pip
python -m pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cu124
python -m pip install -r requirements.txt
```

The NVIDIA driver may report CUDA 13.0; the PyTorch wheel carries its own CUDA
12.4 runtime. Before a full run, verify that PyTorch can actually see the GPU:

```bash
nvidia-smi
python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```

## Local and Server Workflow

Scripts `03`, `04`, and `05` accept the same runtime options:

```text
--device auto|cpu|cuda
--seed INTEGER
--batch-size INTEGER
--output-dir PATH
```

The DNN scripts additionally accept `--epochs`; the DQN accepts `--episodes`.
`auto` selects CUDA when available and otherwise uses CPU. Each checkpoint and
metadata file records the selected device, PyTorch/CUDA version, GPU name, and
training seed.

Use the local machine for code changes, tests, figures, and dashboard work. The
channel generator, exhaustive search, and post-processing scripts (`01`, `02`,
and `06`-`10`) are NumPy/CPU jobs. Use the server mainly for repeated training
of `03`-`05`.

First run a short server smoke test. Its outputs are isolated from `results/`:

```bash
python run_server_experiments.py \
  --device cuda \
  --smoke-test \
  --output-root server_runs/smoke
```

Then run the full experiment with three independent training seeds:

```bash
python run_server_experiments.py \
  --device cuda \
  --seeds 42 123 2026 \
  --batch-size 128 \
  --output-root server_runs/full
```

Results are written to `server_runs/full/seed_<seed>/`. Per-seed capacity,
ratio, and elapsed time are collected in `seed_summary.csv`; their mean and
standard deviation are written to `aggregate_summary.csv`; complete run details
remain in `run_manifest.json`. These directories are ignored by Git so large
checkpoints are not committed accidentally. Use the canonical single-run
commands below when you intentionally want to replace the files in `results/`
and regenerate the comparison/dashboard.

## Main Parameters

Shared experiment constants are defined only in `experiment_config.py`:

- `K` (default `6`)
- `AREA_SIZE`
- `PATHLOSS_EXPONENT`
- `MIN_DISTANCE`
- `TRAIN_SAMPLE_COUNT`
- `TEST_SAMPLE_COUNT`
- `RANDOM_SEED`

## Discrete Transmit-Power Candidates

All methods (full search, DNNs, DQN) share the same discrete candidate set,
defined as `POWER_CANDIDATES` at the top of each script:

```text
[0.0, 0.25, 0.5, 0.75, 1.0]
```

`0.0` means the router is turned **OFF**. Including OFF is important: in an
interference-limited network, the sum-capacity-optimal solution often turns off
weak / strongly-interfering links and serves only a clean subset, so the
power-control problem also becomes a link-selection (on/off) problem. With this
default data, the full-search optimum keeps only about `1.4` of the `6` routers
ON per sample. The `ON_THRESHOLD = 1e-5` used in the analysis cleanly separates
OFF (`0.0`) from ON (`>= 0.25`).

> If you change `POWER_CANDIDATES`, you must regenerate the labels
> (`02_fullsearch_power.py` or `fullsearch_power.m`) because the supervised DNN
> and every capacity ratio are computed against those labels.

### DNN power output

For `K = 6` and `5` candidates, each network outputs `6 x 5 = 30` logits. The
logits are reshaped to `[batch, 6, 5]`, then softmax is applied separately over
the five candidates for each router, so each router selects one candidate
independently.

- The **supervised DNN** (`03`) uses cross entropy against the full-search candidate index.
- The **unsupervised DNN** (`04`) uses no labels. It forms a differentiable
  *soft* (expected) power from the softmax probabilities and maximizes sum
  capacity directly. Note the soft power is a continuous relaxation in
  `[0, 1]`, so its capacity can slightly exceed the discrete full-search optimum
  (`soft_ratio > 1` is possible). The fair, apples-to-apples comparison is the
  **hard** (argmax) power, which is restricted to the discrete candidates.
- The **DQN** (`05`) treats one complete power vector as one action. With `5`
  candidates and `K = 6`, the action space is `5^6 = 15625`. It uses
  `GAMMA = 0` (a one-step contextual bandit) and learns from the sum-capacity
  reward of the selected action. Because the action space is large, the DQN
  typically needs many episodes and is the weakest of the learned methods;
  increase `EPISODES` if you want better coverage.
- The **branching DQN** (`05b`) keeps that one-step setting but gives each
  router its own Q-head, so the output is `K x 5 = 30` values instead of
  `5^K = 15625`. Exploration is epsilon-greedy per router. Every hyperparameter
  matches `05`, which isolates the effect of the architecture. `--reward`
  selects what each head regresses:
  - `global` (default): the shared sum capacity. Turning a router ON raises its
    own rate while the interference it causes lands on the *other* heads, so
    every router reads ON as profitable and too many links stay alive.
  - `difference`: `C(a) - C(a with router k off)`, that router's exact marginal
    contribution, so the harm it does to the others is charged back to it.

  Under independent per-router argmax, factorizing looks costly. Over three
  seeds the joint DQN reaches 88.0% of the full-search optimum, while the
  branching variants reach 82-84% even with four times the episode budget
  (200,000 vs 50,000). Most of that gap comes from the decoding, not from the
  model: independent argmax cannot express a joint choice such as "turn on
  exactly one of routers 1 and 2". Re-ranking the top 10 complete power vectors
  by their real sum capacity (`decoding.py`) lifts branching + global (200,000
  episodes) to 95.6%, ahead of the joint DQN's 91.8% under the same decoding.
  The joint DQN gains only +3.8 %p because it already scores whole vectors,
  which is what makes it the control. At the same 50,000-episode budget the
  joint DQN is still ahead (91.8% vs 86.9%), so the reversal must be quoted
  together with the 4x training difference.

  So accuracy and scalability do not trade off directly: the factorized output
  stays `K x 5`, while a joint output needs `5^K` values (7.81 GB at `K = 10`),
  and the top-N search costs `O(N x K)` regardless of `5^K`. The decoding loss
  is an interference effect and shrinks as link SIR improves (8.3 %p at
  -12.3 dB, 1.7 %p at +17.1 dB for the supervised DNN). See section 9 of
  `PROJECT_PROGRESS.md` for the full comparison.

## Baselines

`06`, `07`, `08` also report two non-AI baselines:

- **All-max**: every router at the maximum candidate power `1.0`.
- **Random**: each router picks a candidate uniformly at random (drawn per sample).

## Run Order

1. Generate channel gain matrices:

```bash
python 01_generate_H.py
```

2. Generate full-search labels (pick **one**):

```bash
python 02_fullsearch_power.py
```

or, in MATLAB:

```matlab
fullsearch_power
```

3. Train and evaluate the supervised DNN:

```bash
python 03_train_dnn.py
```

4. Train and evaluate the unsupervised/direct-optimization DNN:

```bash
python 04_train_unsupervised_dnn.py
```

5. Train and evaluate the one-step DQN, and the branching variant:

```bash
python 05_train_dqn.py
python 05b_train_branching_dqn.py
```

6. Compare all methods:

```bash
python 06_compare_methods.py
```

7. Validate that every model and result belongs to the current configuration:

```bash
python validate_experiment.py
```

8. Generate BER and Shannon-throughput results:

```bash
python 07_ber_simulation.py
python 08_shannon_throughput.py
```

9. Generate presentation figures and dashboard data:

```bash
python 09_generate_figures.py
python 10_export_dashboard_data.py
```

Two further analyses are independent of each other and can be run in any order
after `06`. They write their own CSV, metadata, and figure:

```bash
python 11_energy_analysis.py
python 12_scalability_benchmark.py
```

`11` answers "what does each method cost in transmit power?" and `12` answers
"why not just run full search?". `12` accepts `--k-values` (default `6 8 10`);
it generates its own channels and uses untrained networks, because forward-pass
time does not depend on the trained weights. Measure on an idle machine, since
both numbers are wall-clock timings.

10. Open the dashboard locally:

```bash
python -m http.server 8000
```

Then visit `http://127.0.0.1:8000/dashboard/`.

The older MATLAB visualization remains available as an optional alternative:

```matlab
visualize_network
```
