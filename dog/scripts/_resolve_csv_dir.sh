#!/usr/bin/env bash
# Resolve DogMove CSV export directory (server: dog/data/csv).
resolve_csv_dir() {
  local candidates=(
    "${DOG_CSV_DIR:-}"
    "dog/data/csv"
    "dog/data/DogMoveData/csv"
    "dog/data/vxhx934tbn/export"
  )
  for d in "${candidates[@]}"; do
    [[ -z "$d" ]] && continue
    if [[ -d "$d" ]] && compgen -G "$d/*.csv" > /dev/null; then
      echo "$d"
      return 0
    fi
  done
  echo "ERROR: No DogMove CSV directory found. Set DOG_CSV_DIR or place CSV under dog/data/csv" >&2
  return 1
}
