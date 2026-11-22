#!/usr/bin/env bash
set -uo pipefail
cd "$(dirname "$0")/.."
VASCX_BIN=${VASCX_BIN:?Set VASCX_BIN to the VascX executable.}
PY=${PY:-python}
N_JOBS=${N_JOBS:-16}
mkdir -p data/vascx_raw logs
[ -x "$VASCX_BIN" ] || { echo "vascx not found at $VASCX_BIN (set VASCX_BIN=...)"; exit 1; }

for S in "$@"; do
  PARTS=(data/provider_lists/vascx/${S}_part*.csv)
  [ -f "${PARTS[0]}" ] || { echo "no parts for '$S': generate provider lists with prepare_dme_a22.py, prepare_dme_a22_shift.py or prepare_external.py"; exit 1; }
  for PART in "${PARTS[@]}"; do
    NAME=$(basename "$PART" .csv)
    RAW=data/vascx_raw/$NAME
    QC=data/provider/$S/convert_qc_$NAME.csv
    if [ -f "$QC" ]; then echo "[$(date '+%F %T')] skip $NAME (already converted)"; continue; fi
    N=$(( $(wc -l < "$PART") - 1 ))
    HAVE=$(ls "$RAW/vessels" 2>/dev/null | wc -l)
    if [ "$HAVE" -ne "$N" ] || [ ! -f "$RAW/fovea.csv" ] || [ ! -f "$RAW/bounds.csv" ]; then
      echo "[$(date '+%F %T')] VascX $NAME: $N images -> $RAW   (log: $RAW.log)"
      rm -rf "$RAW"
      if ! "$VASCX_BIN" run-models "$PART" "$RAW" --no-overlay --n_jobs "$N_JOBS" 2>&1 | tee "$RAW.log"; then
        echo "VascX FAILED on $NAME; see $RAW.log. Re-run this script to resume."; exit 1
      fi
    else
      echo "[$(date '+%F %T')] VascX $NAME already complete ($HAVE images)"
    fi
    if ! "$PY" scripts/convert_vascx.py --vascx-dir "$RAW" --list "data/provider_lists/$S.csv" \
         --out "data/provider/$S" --overlays 20; then
      echo "convert FAILED on $NAME; see logs/convert_vascx/. Re-run this script to resume."; exit 1
    fi
    rm -rf "$RAW/preprocessed_rgb"
  done
done
echo "[$(date '+%F %T')] VascX done for: $*"
