#!/usr/bin/env bash
set -euo pipefail

MODEL_PATH=${1:-/Users/leowang/Code/gesture/hand_landmarker.task}

/opt/miniconda3/envs/dino/bin/python /Users/leowang/Code/gesture/hand.py \
  /Users/leowang/Code/gesture/IMG_6374.mp4 \
  --model "$MODEL_PATH" \
  --max-hands 4 \
  --ego-hands 1
