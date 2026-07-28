#!/usr/bin/env bash
set -euo pipefail

DIR="${1:-.}"

if [ ! -d "$DIR" ]; then
  echo "Error: '$DIR' ist kein gültiges Verzeichnis." >&2
  exit 1
fi

count=0
for ext in mp4 mov avi mkv m4v webm MP4 MOV AVI MKV M4V WEBM; do
  for f in "$DIR"/*."$ext"; do
    [ -f "$f" ] || continue
    base="${f%.*}"
    [[ "$base" == *_depth ]] && continue
    mv "$f" "${base}_depth.${ext}"
    echo "Renamed: $(basename "$f") → $(basename "${base}_depth.${ext}")"
    ((count++))
  done
done

echo "Fertig: $count Datei(en) umbenannt."
