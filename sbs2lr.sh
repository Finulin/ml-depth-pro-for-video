#!/bin/bash

# =================================================================================
# Hilfsfunktion
# =================================================================================
show_help() {
cat << EOF
Nutzung: ./sbs2lr.sh [-h] video_sbs.mp4 [ausgabe-prefix]

Splittet ein stereoskopisches Full-SBS-Video (Side-by-Side) in zwei separate
Videos für linkes und rechtes Auge. Das Bild wird mittig geteilt (verlustfreier
Crop) und als ProRes 422 HQ (.mov) gespeichert — praktisch ohne Qualitätsverlust,
ideal zur Weiterbearbeitung. Vorhandenes Audio wird unverändert in beide
Dateien kopiert.

ARGUMENTE:
  video_sbs.mp4     Full-SBS-Quellvideo (linke Bildhälfte = linkes Auge)
  ausgabe-prefix    Prefix für Ausgabedateien
                    (Standard: Eingabename ohne Endung, ein evtl. vorhandenes
                    '_sbs'- oder '_stereo'-Suffix wird entfernt)

AUSGABE:
  <prefix>_L.mov    Linkes Auge  (ProRes 422 HQ)
  <prefix>_R.mov    Rechtes Auge (ProRes 422 HQ)

OPTIONEN:
  -h, --help        Zeigt diese Hilfemeldung

BEISPIELE:
  ./sbs2lr.sh video_sbs.mp4
  ./sbs2lr.sh video_sbs.mp4 mein_projekt

Die erzeugten L/R-Dateien können anschließend z. B. mit ./floating_window.sh
weiterverarbeitet werden.
EOF
}

# =================================================================================
# Parameter-Verarbeitung
# =================================================================================
POSITIONAL=()

while [[ $# -gt 0 ]]; do
    case "$1" in
        -h|--help)
            show_help
            exit 0
            ;;
        *)
            POSITIONAL+=("$1")
            shift
            ;;
    esac
done

INPUT_VIDEO="${POSITIONAL[0]}"
OUTPUT_PREFIX="${POSITIONAL[1]}"

if [ -z "$INPUT_VIDEO" ]; then
    echo "❌ Fehler: Videodatei fehlt."
    echo "Nutzung: ./sbs2lr.sh video_sbs.mp4 [ausgabe-prefix]"
    exit 1
fi

if [ ! -f "$INPUT_VIDEO" ]; then
    echo "❌ Datei nicht gefunden: $INPUT_VIDEO"
    exit 1
fi

for TOOL in ffmpeg ffprobe; do
    if ! command -v "$TOOL" &> /dev/null; then
        echo "❌ Fehler: $TOOL ist nicht installiert."
        exit 1
    fi
done

# Standard-Prefix: Eingabename ohne Endung, ohne '_sbs'/'_stereo'-Suffix
if [ -z "$OUTPUT_PREFIX" ]; then
    OUTPUT_PREFIX="${INPUT_VIDEO%.*}"
    OUTPUT_PREFIX="${OUTPUT_PREFIX%_sbs}"
    OUTPUT_PREFIX="${OUTPUT_PREFIX%_stereo}"
fi

OUTPUT_L="${OUTPUT_PREFIX}_L.mov"
OUTPUT_R="${OUTPUT_PREFIX}_R.mov"

for OUT in "$OUTPUT_L" "$OUTPUT_R"; do
    if [ -e "$OUT" ]; then
        echo "❌ Ausgabedatei existiert bereits: $OUT"
        echo "   Bitte löschen/umbenennen oder anderen Prefix angeben."
        exit 1
    fi
done

# =================================================================================
# Video-Eigenschaften prüfen
# =================================================================================
WIDTH=$(ffprobe -v error -select_streams v:0 -show_entries stream=width -of csv=p=0 "$INPUT_VIDEO")
HEIGHT=$(ffprobe -v error -select_streams v:0 -show_entries stream=height -of csv=p=0 "$INPUT_VIDEO")

if [ -z "$WIDTH" ] || [ -z "$HEIGHT" ]; then
    echo "❌ Fehler: Videoauflösung konnte nicht ermittelt werden."
    exit 1
fi

if (( WIDTH % 2 != 0 )); then
    echo "❌ Fehler: Videobreite ($WIDTH px) ist ungerade und kann nicht sauber halbiert werden."
    exit 1
fi

# Plausibilitätscheck: Full-SBS hat typischerweise ein Seitenverhältnis >= 2:1
if (( WIDTH < 2 * HEIGHT )); then
    echo "⚠️  Warnung: Seitenverhältnis ${WIDTH}x${HEIGHT} ist schmaler als 2:1 —"
    echo "   das sieht nicht nach Full-SBS aus (Half-SBS?). Fahre trotzdem fort."
fi

HALF_WIDTH=$(( WIDTH / 2 ))
echo "📹 Eingabe: $INPUT_VIDEO (${WIDTH}x${HEIGHT}) → 2x ${HALF_WIDTH}x${HEIGHT} (ProRes 422 HQ)"

# =================================================================================
# Splitten: ein Durchlauf, Quelle wird nur einmal dekodiert
# =================================================================================
CMD=(ffmpeg -hide_banner -i "$INPUT_VIDEO"
    -filter_complex "[0:v]crop=iw/2:ih:0:0[left];[0:v]crop=iw/2:ih:iw/2:0[right]"
    -map "[left]"  -map 0:a? -c:v prores_ks -profile:v 3 -vendor apl0 -pix_fmt yuv422p10le -c:a copy "$OUTPUT_L"
    -map "[right]" -map 0:a? -c:v prores_ks -profile:v 3 -vendor apl0 -pix_fmt yuv422p10le -c:a copy "$OUTPUT_R"
)

echo "▶ ${CMD[*]}"
if ! "${CMD[@]}"; then
    echo "❌ Fehler: ffmpeg ist fehlgeschlagen."
    exit 1
fi

echo ""
echo "✅ Fertig:"
for OUT in "$OUTPUT_L" "$OUTPUT_R"; do
    SIZE=$(du -h "$OUT" | cut -f1)
    echo "   $OUT ($SIZE)"
done
echo "💡 Nächster Schritt (optional): ./floating_window.sh für Floating-Window-Balken."
