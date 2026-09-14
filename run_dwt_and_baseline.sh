#!/usr/bin/env bash
set -e

order=(
  "ILI_all_baseline_and_DWT.sh"
  "Exchange_all_baseline_and_DWT.sh"
  "ETTh2_all_baseline_and_DWT.sh"
  "ETTm1_all_baseline_and_DWT.sh"
  "ETTm2_all_baseline_and_DWT.sh"
  "Weather_all_baseline_and_DWT.sh"
  "ECL_all_baseline_and_DWT.sh"
  "Traffic_all_baseline_and_DWT.sh"
)

for f in "${order[@]}"; do
  [[ -f "$f" ]] || { echo "skip $f (not found)"; continue; }
  echo "==> Running: $f"
  bash "$f"
done
