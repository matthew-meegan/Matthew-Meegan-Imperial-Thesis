#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

SOURCE_ROOT="${EXISTING_CROSSOVER_ROOT:-$HOME/abc_thesis}"
DEST="inputs/existing_crossover"
mkdir -p "$DEST"

if [[ ! -d "$SOURCE_ROOT" ]]; then
  echo "[existing crossover] Source directory not found: $SOURCE_ROOT"
  echo "[existing crossover] Keeping the bundled combined_summary.csv only."
  exit 0
fi

if [[ -d "$SOURCE_ROOT/posterior_full_v3" ]]; then
  mkdir -p "$DEST/raw"
  cp -a "$SOURCE_ROOT/posterior_full_v3/." "$DEST/raw/"
  echo "[existing crossover] Copied posterior_full_v3 raw outputs."
else
  echo "[existing crossover] No posterior_full_v3 directory found under $SOURCE_ROOT."
fi

mkdir -p "$DEST/logs"
shopt -s nullglob
logs=("$SOURCE_ROOT"/abc_bil_*.o* "$SOURCE_ROOT"/abc_gar_*.o*)
if (( ${#logs[@]} )); then
  cp -a "${logs[@]}" "$DEST/logs/"
  echo "[existing crossover] Copied ${#logs[@]} PBS log files."
fi

mkdir -p "$DEST/source_snapshot"
for name in \
  abc_posterior_crossover_v3.py \
  models.py discrepancies.py discrepancy_registry.py results_io.py; do
  if [[ -f "$SOURCE_ROOT/$name" ]]; then
    cp -a "$SOURCE_ROOT/$name" "$DEST/source_snapshot/$name"
  fi
done

cat > "$DEST/import_metadata.txt" <<META
Imported at UTC: $(date -u +%Y-%m-%dT%H:%M:%SZ)
Source root: $SOURCE_ROOT
Raw result directory present: $([[ -d "$SOURCE_ROOT/posterior_full_v3" ]] && echo yes || echo no)
META

echo "[existing crossover] Import complete: $DEST"
