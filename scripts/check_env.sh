#!/usr/bin/env bash
# Pre-lab environment check (slide 09). Each command is allowed to fail so the log
# records exactly what is / is not available on the machine.
set +e
run() { echo "\$ $*"; "$@" 2>&1; echo "[exit=$?]"; echo; }
run nvidia-smi
run docker version
run monai-deploy --help
run python -m pip show monai-deploy-app-sdk
run python -m pip show holoscan-cu12 holoscan-cli
run python -m pip check
run docker images
