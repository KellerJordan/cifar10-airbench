# CIFAR-10 harmonic-loss bounty submission

**94.0013% mean test accuracy in 2.44835 s** across 200 fresh runs on a single 400 W NVIDIA A100-SXM4-80GB, using the frozen recipe and seeds 71001–71200. This is a fixed-budget endpoint measured against the published 2.59 s AirBench Muon reference, not a new cross-entropy timing or a measured first crossing.

## Audit the recorded result (CPU only)

From this directory:

```sh
python3 verify_evidence.py
```

The check verifies the archive checksum, verifies each included file against its per-run hashes, checks the seed/configuration set and timing components, and recomputes accuracy from all 200 runs' raw predictions and labels. It checks the resulting counts and timings against [the CSV](verification200.csv) and [summary JSON](verification200.json). It does not run inference or train a model. [The recipe and exact timed operations](RECIPE.md) and [frozen plan](VERIFY200_FREEZE.json) are also provided.

The [evidence archive](v200-organizer-evidence.zip) includes the full scored ledger and prediction/label files, plus the **first** seed's checkpoint and test logits. The other 199 checkpoints and logits are not required to rerun the benchmark; their hashes are recorded and the original files are available on request. The archive also includes the original replay source and package inventory. `packages.txt` inside the archive documents the measured environment and may contain original local wheel paths; it is not a pip requirements file.

## Retrain on an A100

Use Linux x86-64, Python 3.12, a CUDA-capable driver supporting CUDA 12.4, a C++ compiler, and Python development headers. The recorded run used PyTorch 2.4.1+cu124, torchvision 0.19.1+cu124, Triton 3.0.0 and an A100-SXM4-80GB with a 400 W power limit. Compiler/kernel choices and timing can vary with the host. No data or trained state is shared across runs except the standard CIFAR-10 splits and warmed compiler kernels.

From this directory, create a clean environment:

```sh
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install torch==2.4.1 torchvision==0.19.1 --index-url https://download.pytorch.org/whl/cu124
python -m pip install numpy==1.26.4 ninja==1.13.2
python -c 'import torch, torchvision, triton; print(torch.__version__, torchvision.__version__, triton.__version__); assert torch.__version__ == "2.4.1+cu124" and torchvision.__version__ == "0.19.1+cu124" and triton.__version__ == "3.0.0"'
```

Stage the official [CIFAR-10 Python archive](https://www.cs.toronto.edu/~kriz/cifar-10-python.tar.gz) as `replay/cifar10/cifar-10-python.tar.gz` (MD5 `c58f30108f718f92721af3b95e74349a`). Then:

```sh
cd replay
export OMP_NUM_THREADS=1 TORCHINDUCTOR_COMPILE_THREADS=4
python wave2/prepare_data.py
python - <<'PY'
import json
from pathlib import Path
load = lambda path: json.loads(Path(path).read_text())
assert load('artifacts/data_manifest.json') == load('reference/data_manifest.json'), 'CIFAR-10 tensor archive mismatch'
Path('data.ok').touch()
PY
python sprint/replay.py --job runs/v200_conf_lift_71001/job.json --seed 71001 --n 200 --out replay-out
```

The final command launches an unscored full-graph warmup, then all 200 fresh trainings in order. It writes `replay-out/summary.json` and retains all per-seed outputs (allow about 1 GB for these outputs alone). For a wiring check rather than a verification of the mean, use `--n 1 --out replay-smoke` instead.

## Check the original checkpoint

Still in `replay/`, extract the archived first attempt and run inference (untimed):

```sh
python -m zipfile -l ../v200-organizer-evidence.zip | grep 'runs/v200_conf_lift_71001/'
unzip -oq ../v200-organizer-evidence.zip 'runs/v200_conf_lift_71001/*'
python sprint/check_saved.py runs/v200_conf_lift_71001
```

The recorded [replay check](replay-check.json) used the same A100 in fresh processes. Loading the original weights and independently retraining the first seed each reproduced all 10,000 predictions. Neither smoke test counts toward the primary 200.

The pinned AirBench evaluator and Hiverge donor are included unchanged under `replay/`, with their licenses. The harmonic head and frozen verification clock are implemented in [`replay/sprint/worker.py`](replay/sprint/worker.py) and [`replay/sprint/verify_fast_worker.py`](replay/sprint/verify_fast_worker.py), respectively.
