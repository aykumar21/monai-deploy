# MONAI Deploy Assignment: Model → Application → MAP

Graduate Institute of Computer Science and Information Engineering, National Chung Cheng University

Name: Ayush Kumar · Enrollment Number: 614410172

Course material: *MONAI Deploy* slides (2026-12-01), SDK 3.5.0 teaching baseline. Deadline 2026-12-08 23:59.

The step-by-step report (what was done at each step, the commands, the results and the problems hit) is
[`report/MONAI_Deploy_Report.pdf`](report/MONAI_Deploy_Report.pdf), with its LaTeX source in `report/`.

## Layout

| Path | What it is |
| --- | --- |
| `requirements-pinned.txt` | Exact environment (SDK 3.5.0, Holoscan 3.11, holoscan-cli 4.2, torch 2.6, MONAI 1.5) |
| `scripts/check_env.sh` | Pre-lab environment check (slide 09); output in `logs/check_env_cloud.log` |
| `lab1_simple_imaging/app/` | Simple Imaging App. Branch `lab1-baseline` = official code; `main` = modified |
| `lab1_simple_imaging/results/` | Baseline and modified outputs, per-stage images, comparison figure, `git diff` |
| `lab1_simple_imaging/tests/` | Unit and integration tests (pytest) |
| `lab2_mednist/official/` | Official 2-operator MedNIST example (unchanged) |
| `lab2_mednist/app/` | Refactored 4-operator app: Loader → Inference → ConfidenceCheck → ResultWriter (+ DICOM SR) |
| `lab2_mednist/models/model/classifier.zip` | TorchScript MedNIST classifier (see *Model* below) |
| `lab2_mednist/model_training/` | Training script and log used to produce the model |
| `lab2_mednist/input/`, `input_batch/` | Single test image; batch with one test image per class + ambiguous/out-of-distribution images |
| `lab2_mednist/results/` | Local runs: official app, refactored app (single and batch) |
| `lab3_packaging/` | MAP packaging: generated `app.json` / `pkg.json` / `Dockerfile`, build-and-run script, logs |
| `scripts/compare_outputs.py` | Local vs MAP consistency check (pixel-exact images, JSON probabilities within 1e-5) |

## Reproduce

```bash
python3.12 -m venv .venv && source .venv/bin/activate
pip install -r requirements-pinned.txt

# Lab 1 (Checkpoints 1-2)
export HOLOSCAN_INPUT_PATH=lab1_simple_imaging/app/input HOLOSCAN_OUTPUT_PATH=out_lab1
python lab1_simple_imaging/app/app.py
git diff origin/lab1-baseline -- lab1_simple_imaging/app   # the modification

# Lab 2 (Checkpoints 3-4)
export HOLOSCAN_INPUT_PATH=lab2_mednist/input/sample.jpeg \
       HOLOSCAN_MODEL_PATH=lab2_mednist/models/model/classifier.zip \
       HOLOSCAN_OUTPUT_PATH=out_lab2
python lab2_mednist/app/app.py && cat out_lab2/output.json

# Tests
python -m pytest -q lab1_simple_imaging/tests lab2_mednist/tests

# Lab 3 (Checkpoints 5-6 + MedNIST MAP): needs Docker and access to nvcr.io
bash lab3_packaging/build_and_run_map.sh
```

On a machine without an NVIDIA driver, Holoscan prints a `cudaGetDeviceCount` warning and runs with
CPU-only data handling; all of Labs 1 and 2 run that way. If `torch` and `holoscan` are installed in the
same environment, `torch` 2.6 pins `nvidia-cuda-runtime-cu12` 12.4, which is older than Holoscan 3.11 needs
(`undefined symbol: cudaGetDriverEntryPointByVersion`). Preload a 12.9 `libcudart.so.12` first (see report §2).

## Model

The prebuilt `classifier.zip` referenced by the slides is on an access-controlled Google Drive. The model in
this repository was trained with the official tutorial recipe (`notebooks/tutorials/02_mednist_app.ipynb`
in the SDK): DenseNet121 (2-D, 1 input channel, 6 classes), the same transforms and the same class order.
It therefore has the same input/output contract as the official file. The differences are a held-out
stratified test split, lr 1e-4 and 1 epoch on CPU. Test accuracy and the confusion matrix are in
`lab2_mednist/model_training/training_log.json`. Dropping the official `classifier.zip` into
`lab2_mednist/models/model/` needs no code change.

MedNIST is an image-*type* classification teaching dataset. Nothing here is a diagnostic model.
