#!/usr/bin/env bash
# Lab 3 (slides 26-32): package both apps as MAPs, run them, and compare MAP output with the local run.
#
# Needs: Linux or WSL2 with Docker (Docker Desktop's WSL integration works), internet access to nvcr.io,
# PyPI and the Ubuntu/NVIDIA apt mirrors, ~15 GB free disk. An NVIDIA GPU + NVIDIA Container Toolkit is
# used if present; without one the MAP is started with plain `docker run` on the CPU.
#
#   bash lab3_packaging/build_and_run_map.sh          # from the repository root
#
# Every step's output is written to lab3_packaging/logs/ so it can be committed as evidence.
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
LOGS="$ROOT/lab3_packaging/logs"; RES="$ROOT/lab3_packaging/results"
mkdir -p "$LOGS" "$RES"
step() { echo; echo "=== $* ==="; }

step "0. Python environment pinned to the course baseline (SDK 3.5.0, Holoscan 3.x, CLI < 4.3)"
if [ ! -x .venv/bin/python ]; then python3 -m venv .venv || exit 1; fi
# shellcheck disable=SC1091
source .venv/bin/activate
pip install -q -r requirements-pinned.txt || exit 1
export PYTHONWARNINGS=ignore
bash scripts/check_env.sh > "$LOGS/check_env.log" 2>&1
HAS_GPU=0; nvidia-smi > /dev/null 2>&1 && docker info 2>/dev/null | grep -qi nvidia && HAS_GPU=1
echo "NVIDIA GPU usable from Docker: $HAS_GPU" | tee -a "$LOGS/check_env.log"

run_map() {  # run_map <tag> <input dir> <output dir>
  local tag="$1" in="$2" out="$3"
  rm -rf "$out"; mkdir -p "$out"; chmod 777 "$out"
  if [ "$HAS_GPU" = 1 ]; then
    monai-deploy run "$tag" -i "$in" -o "$out"
  else  # same container, same entrypoint, just without --gpus / NVIDIA runtime
    docker run --rm -v "$(realpath "$in")":/var/holoscan/input:ro -v "$(realpath "$out")":/var/holoscan/output "$tag"
  fi
}

# ---------------------------------------------------------------- Simple Imaging App (Checkpoints 5-6)
APP=lab1_simple_imaging/app
step "1. Package simple_imaging_app (Checkpoint 5)"
# --cuda 12 is required: holoscan-cli 4.x defaults to CUDA 13, which does not match holoscan-cu12 3.x.
monai-deploy package "$APP" -c "$APP/app.yaml" -t simple_app:1.0 --platform x86_64 --cuda 12 -l DEBUG \
  2>&1 | tee "$LOGS/package_simple_app.log"
docker images | grep -E "REPOSITORY|simple_app" | tee "$LOGS/docker_images_simple_app.log"
TAG=simple_app-x64-workstation-dgpu-linux-amd64:1.0

step "2. Inspect the MAP manifest and run it (Checkpoint 6)"
docker run --rm "$TAG" show 2>&1 | tee "$LOGS/map_show_simple_app.log"
run_map "$TAG" "$APP/input" "$RES/simple_app_map" 2>&1 | tee "$LOGS/run_simple_app_map.log"
HOLOSCAN_INPUT_PATH="$APP/input" HOLOSCAN_OUTPUT_PATH="$RES/simple_app_local" python "$APP/app.py" \
  > "$LOGS/run_simple_app_local.log" 2>&1
python scripts/compare_outputs.py images "$RES/simple_app_local" "$RES/simple_app_map" \
  2>&1 | tee "$LOGS/compare_simple_app.log"

# ---------------------------------------------------------------- MedNIST classifier (advanced, slide 31)
APP=lab2_mednist/app
MODEL=lab2_mednist/models/model/classifier.zip
step "3. Package the 4-operator MedNIST app with its model"
monai-deploy package "$APP" -c "$APP/app.yaml" -t mednist_app:1.0 --models "$MODEL" --platform x86_64 \
  --cuda 12 -l DEBUG 2>&1 | tee "$LOGS/package_mednist_app.log"
docker images | grep -E "REPOSITORY|mednist_app" | tee "$LOGS/docker_images_mednist_app.log"
TAG=mednist_app-x64-workstation-dgpu-linux-amd64:1.0

step "4. Run the MedNIST MAP on the batch input and compare with the local run"
docker run --rm "$TAG" show 2>&1 | tee "$LOGS/map_show_mednist_app.log"
run_map "$TAG" lab2_mednist/input_batch "$RES/mednist_map" 2>&1 | tee "$LOGS/run_mednist_map.log"
HOLOSCAN_INPUT_PATH=lab2_mednist/input_batch HOLOSCAN_MODEL_PATH="$MODEL" \
  HOLOSCAN_OUTPUT_PATH="$RES/mednist_local" python "$APP/app.py" > "$LOGS/run_mednist_local.log" 2>&1
python scripts/compare_outputs.py json "$RES/mednist_local/output.json" "$RES/mednist_map/output.json" \
  2>&1 | tee "$LOGS/compare_mednist.log"

step "Done. Commit lab3_packaging/logs and lab3_packaging/results."
