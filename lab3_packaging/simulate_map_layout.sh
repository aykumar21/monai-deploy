#!/usr/bin/env bash
# Run both apps the way the MAP entrypoint does (python3 /opt/holoscan/app with the app.json environment),
# but from a temporary directory tree instead of a container. Used where Docker images cannot be pulled.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"; S="$(mktemp -d)"
mk() { rm -rf "$S/$1"; mkdir -p "$S/$1/opt/holoscan/app" "$S/$1/var/holoscan/input" "$S/$1/var/holoscan/output"; }
mk simple; cp -r "$ROOT/lab1_simple_imaging/app/." "$S/simple/opt/holoscan/app/"; rm -rf "$S/simple/opt/holoscan/app/input"
cp "$ROOT"/lab1_simple_imaging/app/input/* "$S/simple/var/holoscan/input/"
(cd "$S/simple/var/holoscan" && HOLOSCAN_INPUT_PATH=$PWD/input HOLOSCAN_OUTPUT_PATH=$PWD/output \
  HOLOSCAN_MODEL_PATH="$S/simple/opt/holoscan/models" python3 "$S/simple/opt/holoscan/app")
python3 "$ROOT/scripts/compare_outputs.py" images "$ROOT/lab1_simple_imaging/results/modified" "$S/simple/var/holoscan/output"
mk mednist; mkdir -p "$S/mednist/opt/holoscan/models/classifier"   # same layout as pkg.json "models"
cp "$ROOT/lab2_mednist/models/model/classifier.zip" "$S/mednist/opt/holoscan/models/classifier/"
cp -r "$ROOT/lab2_mednist/app/." "$S/mednist/opt/holoscan/app/"; cp "$ROOT"/lab2_mednist/input_batch/*.jpeg "$S/mednist/var/holoscan/input/"
(cd "$S/mednist/var/holoscan" && HOLOSCAN_INPUT_PATH=$PWD/input HOLOSCAN_OUTPUT_PATH=$PWD/output \
  HOLOSCAN_MODEL_PATH="$S/mednist/opt/holoscan/models" python3 "$S/mednist/opt/holoscan/app")
python3 "$ROOT/scripts/compare_outputs.py" json "$ROOT/lab2_mednist/results/refactored_batch/output.json" \
  "$S/mednist/var/holoscan/output/output.json"
