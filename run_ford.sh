#!/usr/bin/env bash
# A fixed configuration: select the checkpoint on validation, evaluate test once.
set -euo pipefail
cd "$(dirname "$0")"
flags=()
case "${1:-unknown}" in
  unknown) ;;
  known) flags+=(--use_rxn_class) ;;
  *) echo "Usage: bash run_ford.sh [unknown|known]" >&2; exit 2 ;;
esac
python get_data.py --verify
log=$(mktemp)
trap 'rm -f "$log"' EXIT
python -u train.py "${flags[@]}" --objective paper --epochs 200 --seed "${SEED:-42}" | tee "$log"
run_dir=$(sed -n 's/^Run directory: //p' "$log")
test -f "$run_dir/best.pt"
python eval.py "${flags[@]}" --experiments "$(basename "$run_dir")" \
  --checkpoint best.pt --split test --length_penalty 0.1
