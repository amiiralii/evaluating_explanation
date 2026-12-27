#!/bin/sh
# Run experiment4 on every dataset, for seeds 0-19 and again for 20-39.
# One process per dataset and seed set; see experiment2/sweep.sh for why that is
# valid and why PYTHONHASHSEED is pinned. Largest files go first.
#
# Usage:  sh experiment4/sweep.sh [jobs] [data-dir] [budget]    defaults: 10  data/optimize  50
# Writes: experiment4/results/cells_b<budget>_s<first seed>.csv

cd "$(dirname "$0")/.." || exit 1
export PYTHONHASHSEED=0 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
JOBS=${1:-10}; DATA=${2:-data/optimize}; export B=${3:-50}
OUT=experiment4/results
export TMP4=$(mktemp -d)
N=$(find "$DATA" -name '*.csv' | wc -l | tr -d ' ')
find "$DATA" -name '*.csv' -print0 | xargs -0 ls -S \
  | awk '{print "0 " $0; print "20 " $0}' \
  | xargs -P "$JOBS" -n 2 sh -c \
      'nice python3 experiment4/experiment4_separate.py -c 1 -B "$B" -o "$1" -f "$2" \
         > "$TMP4/$1_$(basename "$2")" 2>> "$TMP4/err"' _
for s in 0 20; do
  F=$OUT/cells_b${B}_s$s.csv
  cat "$TMP4"/${s}_*.csv | sort > "$F"
  GOT=$(cut -d, -f1 "$F" | uniq | wc -l | tr -d ' ')
  echo "$GOT of $N datasets -> $F"
  [ "$GOT" -eq "$N" ] || echo "WARNING: $((N - GOT)) missing"
done
cp "$TMP4/err" "$OUT/sweep.err"
