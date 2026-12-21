#!/usr/bin/env bash
# Run from a fresh checkout after preparing the two inputs and environments.
set -euo pipefail
umask 077
cd "$(dirname "$0")/.."
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
workers=${WORKERS:-1}
stage=${1:-personal}
case "$stage" in
  personal)
    bash scripts/run_full_pipeline.sh
    python scripts/publication.py
    ;;
  sensitivity)
    for ds in geolife simdrive100; do
      for fraction in 33 50 80; do
        python scripts/run_motion.py "$ds" --prefix "$fraction" --workers "$workers"
      done
      python scripts/run_motion.py "$ds" --weights --workers "$workers"
    done
    python scripts/publication.py --sensitivity
    ;;
  prepare)
    python scripts/neural_data.py --workers "$workers"
    ;;
  pilot|train)
    mode=full
    seeds=(20260810 20260811 20260812 20260813 20260814)
    if [[ "$stage" == pilot ]]; then
      mode=pilot
      seeds=(20260810)
    fi
    python scripts/transgte_graph.py
    for panel in geolife_chronological geolife_random_seed13 simdrive100_chronological beijing_chronological beijing_random_seed13; do
      python scripts/train_joint.py "$panel" "$mode"
    done
    for seed in "${seeds[@]}"; do
      for panel in simdrive100_chronological beijing_chronological beijing_random_seed13; do
        python scripts/train_transgte.py "$panel" "$seed" "$mode"
      done
    done
    ;;
  evaluate)
    python scripts/neural_score.py --workers "$workers"
    python scripts/neural_report.py
    ;;
  *)
    echo "Usage: bash scripts/reproduce.sh {personal|sensitivity|prepare|pilot|train|evaluate}" >&2
    exit 2
    ;;
esac
