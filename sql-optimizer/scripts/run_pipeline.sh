#!/usr/bin/env bash
# Runs the full pipeline: data -> workload -> plans -> train -> evaluate.
# Usage: ./scripts/run_pipeline.sh [scale] [per_template]
#   scale        dataset size multiplier (default 1.0; ~0.2 for a quick test)
#   per_template queries per template (default 40)
set -euo pipefail
cd "$(dirname "$0")/.."
SCALE="${1:-1.0}"
PER_TEMPLATE="${2:-40}"

python3 cli.py generate --scale "$SCALE"
python3 cli.py workload --per-template "$PER_TEMPLATE"
python3 cli.py collect --repeat 3 --timeout-ms 20000
python3 cli.py train --model gbm
python3 cli.py evaluate --model gbm --seed 0
echo "Done. See experiments/gbm_seed0/report.md"
