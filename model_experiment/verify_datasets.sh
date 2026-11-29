#!/usr/bin/env bash
# Verify the shape of generated dataset CSVs against generate_dataset.py's model.
#
#   ./verify_datasets.sh dataset/*.csv
#   EXACT=1 ./verify_datasets.sh ...     # also run wc -l (slow: minutes per 40GB file)
#
# generate_dataset.py writes fixed-width rows (19-char timestamp, %.6f values in
# [0,1] = 8 chars each), so row count is derivable exactly from file size:
#     row_bytes = 19 + n*(1+8) + 1
# EXACT=1 confirms that assumption with a real line count.
set -uo pipefail
EXACT="${EXACT:-0}"

printf "%-34s %10s %6s %14s %14s %9s %s\n" \
  FILE SIZE_GiB COLS ROWS_FROM_SIZE ROWS_WC ROW_B FIRST_TS
for f in "$@"; do
  [[ -f "$f" ]] || { printf "%-34s  MISSING\n" "$(basename "$f")"; continue; }

  bytes=$(stat -c%s "$f" 2>/dev/null || stat -f%z "$f")
  header=$(head -1 "$f")
  ncol=$(( $(awk -F',' '{print NF; exit}' <<< "$header") - 1 ))
  hbytes=$(( ${#header} + 1 ))
  rowb=$(( 19 + ncol * 9 + 1 ))
  rows_calc=$(( (bytes - hbytes) / rowb ))
  rem=$(( (bytes - hbytes) % rowb ))

  first_ts=$(sed -n 2p "$f" | cut -d',' -f1)
  actual_rowb=$(sed -n 2p "$f" | wc -c | tr -d ' ')

  rows_wc="-"
  if [[ "$EXACT" == "1" ]]; then
    rows_wc=$(( $(wc -l < "$f") - 1 ))
  fi

  printf "%-34s %10.2f %6d %14s %14s %9s %s" \
    "$(basename "$f")" "$(awk "BEGIN{print $bytes/1073741824}")" \
    "$ncol" "$rows_calc" "$rows_wc" "$actual_rowb" "$first_ts"
  [[ "$rem" -ne 0 ]] && printf "  <-- NOT fixed-width (remainder %d)" "$rem"
  [[ "$actual_rowb" -ne "$rowb" ]] && printf "  <-- row width %d != predicted %d" "$actual_rowb" "$rowb"
  [[ "$rows_wc" != "-" && "$rows_wc" -ne "$rows_calc" ]] && printf "  <-- wc DISAGREES"
  printf "\n"
done

cat <<'NOTE'

Columns: number of DATA columns (excludes `date`). Expected 50.
ROWS_FROM_SIZE is exact when rows are fixed-width; a remainder or a row-width
mismatch means the file was not produced by the documented generator settings.
Timespan at freq=min:  rows/60/24 days.  At freq=h after resampling: rows/60 steps.
NOTE
