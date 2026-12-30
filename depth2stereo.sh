#!/bin/bash

# =================================================================================
# Hilfsfunktion
# =================================================================================
show_help() {
cat << EOF
Nutzung: ./depth2stereo.sh [-h] [--format FORMAT] [--divergence N] [--convergence N]
                           [--inpainting MODE] [--fps N]
                           video.mp4 [ausgabe-prefix]
         ./depth2stereo.sh [-h] [Optionen] verzeichnis/

Erstellt ein Stereovideo aus einem Originalvideo und zugehörigen Tiefenkarten.

ARGUMENTE:
  video.mp4         Pfad zum Originalvideo. (Erforderlich im Einzel-Modus)
  verzeichnis/      Verzeichnis mit Videodateien. Batch-Modus: alle Videos werden
                    nacheinander mit den angegebenen Optionen verarbeitet.
  ausgabe-prefix    Präfix für die Ausgabedatei(en). (Standard: <basisname>_stereo)

  Endet der RGB-Quellname auf _input (z.B. clip_input.mp4), wird dieses Suffix
  für die Tiefen-Suche und die Ausgabe-Benennung entfernt → Basisname 'clip'.

  Die Tiefendaten werden automatisch im selben Verzeichnis wie das Video gesucht
  (<basisname> = Quellname ohne _input, mit Rückfall auf den vollen Namen):
    1. <basisname>_depth.npz    (bevorzugt, aus video2depth.sh --save-npz)
    2. <basisname>_depthmap.mp4
    3. <basisname>_depth.mp4
  Mit --depth PATH kann stattdessen eine Tiefendatei explizit vorgegeben werden
  (überschreibt die automatische Suche; nur im Einzel-Modus).

OPTIONEN:
  -h, --help        Zeigt diese Hilfenachricht an.
  --depth PATH      Explizite Tiefendatei (NPZ oder Depth-Video). Überschreibt die
                    automatische Suche. Nur im Einzel-Modus wirksam.
  --format FORMAT   Ausgabeformat:
                    'half-sbs'   : L|R nebeneinander, je W/2 Breite (Standard)
                    'full-sbs'   : L|R nebeneinander, volle Auflösung (2W×H)
                    'top-bottom' : L über R (W×2H)
                    'anaglyph'   : Rot-Cyan-Anaglyphe (W×H)
                    'lr'         : Zwei separate Dateien (_L.mp4 / _R.mp4)
  --divergence N    Parallaxbetrag in % der Bildbreite. (Standard: 2.5)
  --convergence N   Nullparallax-Ebene 0.0–1.0. (Standard: 0.5)
                    Bei --convergence-mode sod_v1 stattdessen die Position
                    innerhalb des erkannten Motivs (0.5 = Motivmitte).
  --convergence-mode M  Wie die Nullparallax-Ebene bestimmt wird:
                    'constant' : Fester Wert aus --convergence (Standard)
                    'sod_v1'   : Automatisch pro Frame — das iw3-Modell iw3_sod_v1
                                 segmentiert das Hauptmotiv und legt die Ebene auf
                                 dessen Tiefe. Sinnvoll bei wechselnder Motivdistanz.
  --convergence-ema-decay F  EMA-Glättung der automatischen Konvergenz über die
                    Frames (0.0 = keine, 0.99 = sehr träge). Standard: 0.9.
                    Nur wirksam mit --convergence-mode sod_v1.
  --inpainting MODE Stereo-Methode / Hole-Filling:
                    'geometric'      : Direktionales Auffüllen + morphologisches Closing (Standard)
                    'lama'           : LaMa ML-Inpainting (pip install simple-lama-inpainting==0.1.0)
                    'none'           : Kein Auffüllen (Forward-Warp)
                    'row_flow'       : nunif RowFlowV3 ML-Backward-Warp (kein Ghosting)
                    'row_flow_v3_sym': symmetrischer RowFlowV3, ca. 2x schneller
                    'mlbw_l2'        : nunif MLBW-L2 Multi-Layer Backward-Warp
                    'mlbw_l2s'       : kleines MLBW-L2 (weniger Speicher)
                    'mlbw_l4'        : nunif MLBW-L4 Multi-Layer Backward-Warp
                    'mlbw_l4s'       : kleines MLBW-L4 (weniger Speicher)
                    'monobw'         : heuristischer Backward-Warp ohne ML-Gewichte,
                                       ähnlich row_flow, aber schneller (nunif-dev)
                    'forward_inpaint': Forward-Warp + nunif LightInpaint V1
                    'mlbw_inpaint'   : MLBW Backward-Warp + nunif LightInpaint V1
                    'monobw_inpaint' : MonoBW Backward-Warp + nunif LightInpaint V1
                                       (nunif-dev)
                    monobw/monobw_inpaint brauchen --nunif-ref dev.
                    Die MLBW-Modelle sind bis Divergenz 10.0 trainiert (row_flow
                      bis 5.0); das Level d1/d2/d3 wählt iw3 selbst.
                    ML-Methoden: nunif wird beim ersten Aufruf automatisch
                      nach ~/.cache/nunif_repo geklont.
  --inpaint-model N Name eines alternativen Inpaint-Modells (Standard:
                    light_inpaint_v1). Modelle werden in
                    ~/.cache/nunif_repo/iw3/inpaint_models.yml definiert;
                    Vorlage: inpaint_models.yml.sample im selben Verzeichnis.
                    Nur bei forward_inpaint / mlbw_inpaint / monobw_inpaint.
  --inpaint-overlap-frames N [M]  Kontext-Frames der Video-Inpaint-Modelle vor
                    und nach jedem 12-Frame-Block (ein Wert = beide, zwei Werte =
                    VOR NACH). Mehr = ruhiger, aber langsamer. Standard: 3;
                    VOR + NACH höchstens 11. Nur bei *_inpaint.
  --update-nunif    Vor dem Lauf den nunif-Stand aktualisieren ('git pull' im Klon
                    ~/.cache/nunif_repo bzw. mit --nunif-ref den Ref neu holen).
                    Schlägt das fehl, wird mit dem vorhandenen Stand weitergearbeitet.
  --nunif-ref REF   nunif-Branch/-Tag/-Commit für diesen Lauf (z. B. dev). Liegt als
                    eigener git-Worktree in ~/.cache/nunif_repo@REF; der Klon und
                    Läufe ohne diese Option bleiben unverändert. dev ist unveröffentlicht
                    und kann instabil sein.
  --synthetic-view M  Welches Auge synthetisiert wird:
                    'both'  : Beide Augen (Standard)
                    'right' : Nur rechtes Auge, linkes = Original (schneller)
                    'left'  : Nur linkes Auge, rechtes = Original
  --anaglyph-method M  Anaglyphen-Verfahren (nur bei --format anaglyph):
                    'dubois'     : Optimierte Matrix-Methode (Standard, empfohlen)
                    'half-color' : Linkes Auge grau/Rot, rechtes farbig/Cyan
                    'color'      : Einfache Kanal-Trennung Rot-Cyan
                    'gray'       : Beide Augen grau, Rot-Cyan
                    'amber-blue' : Gelb/Amber links, Blau rechts
                    'wimmer'     : Wimmer's Optimized (G*0.7+B*0.3 als Rot-Kanal)
  --depth-near MODE Welcher Tonwert bedeutet 'nah':
                    'white' : Weiß=nah, Schwarz=fern (Standard, Ausgabe von video2depth.sh)
                    'black' : Schwarz=nah, Weiß=fern
  --norm-mode MODE  Tiefen-Normalisierung für den Stereo-Warp:
                    'global' : feste Skala über den ganzen Clip (Standard, stabile Konvergenz)
                    'none'   : Tiefenquelle unverändert (nur [0,1]-Clip); für bereits
                               normalisierte/angepasste Depthmaps, NICHT für rohe NPZ.
  --norm-clip N     Perzentil zum Kürzen der globalen Skala (nur bei --norm-mode global,
                    Standard: 0.5). 0 = exaktes globales Min/Max.
  --inpaint-fp32    *_inpaint-Methoden in FP32 statt AMP/FP16 (langsamer, bit-genau).
                    Standard: AMP/FP16 (iw3-Standardverhalten).
  --max-width N     Maximale Breite für ML-Inferenz. Frames werden vorher verkleinert
                      und danach zurückskaliert. Senkt Rechenaufwand stark
                      (z.B. --max-width 960 für halbe Auflösung).
                      Wirkt bei allen ML-Methoden (row_flow*, mlbw_*, monobw*,
                      forward_inpaint); bei monobw nur auf die Tiefe, das RGB bleibt
                      voll aufgelöst. Die klassischen Methoden (none, geometric, lama)
                      rechnen immer in voller Auflösung.
  --edge-dilation N   Tiefenkanten-Dilation in Pixeln vor dem Stereo-Warp (Standard: 0).
                      Bläht Vordergrundbereiche in Hintergrundkanten hinein, reduziert
                      Säume im Stereobild. Empfohlen: 2–8 Pixel.
  --inner-dilation N  Hole-Maske vor dem Inpainting aufblähen (Standard: 0)
                      Nur bei ML-Inpaint (forward_inpaint, mlbw_inpaint, monobw_inpaint).
  --outer-dilation N  Hole-Maske nach dem Inpainting aufblähen (Standard: 0)
                      Nur bei ML-Inpaint (forward_inpaint, mlbw_inpaint, monobw_inpaint).
  --reflect-pad     Bildränder vor dem Warp spiegeln (reduziert Randartefakte beim Inpainting).
                    Nach dem Warp wird das Padding automatisch wieder entfernt.
  --reflect-pad-frac F  Padding-Größe als Anteil der Bildgröße (Standard: 0.0625 = 6.25%%).
  --floating-window   Floating Window direkt in die Ausgabe einbrennen: schwarze Randbalken,
                      deren Breite pro Frame aus der Tiefenkarte abgeleitet wird (verhindert
                      Fensterverletzungen am Bildrand). Keine separate Datei.
                      Mit --convergence-mode sod_v1 ZWINGEND diesen Weg nutzen statt des
                      nachgelagerten ./floating_window.sh — nur hier ist die frameweise
                      Konvergenzebene bekannt, gegen die die Balken zu berechnen sind.
  --fw-smoothing N    Zeitliche Glättung der FW-Balken in Frames: sofort rein, langsam raus
                      (Standard: 12). Nur wirksam mit --floating-window.
  --max-bar-pct P     Deckelung der FW-Balkenbreite in % der Bildbreite (Standard: 7 = 134 px
                      bei 1920). Schützt vor Ausreißern in der Tiefenkarte, die sonst das
                      halbe Bild schwarz zögen. Erlaubt 0.5…100; 100 schaltet die Deckelung ab.
  --fps N           FPS überschreiben (Standard: aus Quellvideo)

BEISPIELE:
  ./depth2stereo.sh video.mp4
  ./depth2stereo.sh video.mp4 --format anaglyph
  ./depth2stereo.sh video.mp4 --format lr --divergence 3.0
  ./depth2stereo.sh video.mp4 --format half-sbs --inpainting lama
  ./depth2stereo.sh video.mp4 --inpainting row_flow
  ./depth2stereo.sh video.mp4 --inpainting mlbw_inpaint --format anaglyph
  ./depth2stereo.sh video.mp4 --divergence 2.0 --convergence 0.4
  ./depth2stereo.sh video.mp4 --convergence-mode sod_v1
  ./depth2stereo.sh video.mp4 --inpainting mlbw_l2s --divergence 6.0
  ./depth2stereo.sh video.mp4 --inpainting monobw_inpaint --nunif-ref dev
  ./depth2stereo.sh /Volumes/Videos/scenes/ --format anaglyph --inpainting mlbw_inpaint
EOF
}

# =================================================================================
# Parameter-Verarbeitung
# =================================================================================
EXTRA_ARGS=()
POSITIONAL=()
DEPTH_OVERRIDE=""

while [[ $# -gt 0 ]]; do
    case "$1" in
        -h|--help)
            show_help
            exit 0
            ;;
        --depth)
            DEPTH_OVERRIDE="$2"
            shift 2
            ;;
        --format|--divergence|--convergence|--convergence-mode|--convergence-ema-decay|--inpainting|--inpaint-model|--synthetic-view|--anaglyph-method|--depth-near|--norm-mode|--norm-clip|--max-width|--edge-dilation|--inner-dilation|--outer-dilation|--reflect-pad-frac|--fps|--fw-smoothing|--max-bar-pct|--nunif-ref)
            EXTRA_ARGS+=("$1" "$2")
            shift 2
            ;;
        --inpaint-overlap-frames)
            # Ein oder zwei Werte (VOR [NACH]) — ein zweiter Wert ist eine reine Zahl.
            EXTRA_ARGS+=("$1" "$2")
            shift 2
            if [[ $# -gt 0 && "$1" =~ ^[0-9]+$ ]]; then
                EXTRA_ARGS+=("$1")
                shift
            fi
            ;;
        --reflect-pad|--inpaint-fp32|--floating-window|--update-nunif)
            EXTRA_ARGS+=("$1")
            shift
            ;;
        *)
            POSITIONAL+=("$1")
            shift
            ;;
    esac
done

source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate depth-pro-for-video

# =================================================================================
# Verarbeitungsfunktion für ein einzelnes Video
# =================================================================================
process_video() {
    local INPUT_VIDEO
    INPUT_VIDEO=$(realpath "$1")
    local OUTPUT_PREFIX="$2"

    if [ ! -f "$INPUT_VIDEO" ]; then
        echo "❌ Datei nicht gefunden: $INPUT_VIDEO"
        return 1
    fi

    local DIR_SOURCE VIDEO_NAME BASE_NAME
    DIR_SOURCE=$(dirname "$INPUT_VIDEO")
    VIDEO_NAME=$(basename "$INPUT_VIDEO" | cut -f 1 -d '.')

    # RGB-Quellvideos dürfen auf _input enden (z.B. clip_input.mp4). Für die
    # Tiefen-Suche und die Ausgabe-Benennung wird dieses Suffix entfernt, damit
    # clip_input.mp4 zu clip_depth.npz / clip_stereo… passt.
    BASE_NAME="$VIDEO_NAME"
    [[ "$BASE_NAME" == *_input ]] && BASE_NAME="${BASE_NAME%_input}"

    # Tiefendaten: expliziter Override (--depth) oder automatische Suche.
    # Kandidaten-Basisnamen: erst der um _input bereinigte, dann der volle Name.
    local DEPTH_FILE=""
    if [ -n "$DEPTH_OVERRIDE" ]; then
        if [ ! -f "$DEPTH_OVERRIDE" ]; then
            echo "❌ Angegebene Tiefendatei nicht gefunden: $DEPTH_OVERRIDE"
            return 1
        fi
        DEPTH_FILE=$(realpath "$DEPTH_OVERRIDE")
    else
        local CANDIDATES=("$BASE_NAME")
        [ "$BASE_NAME" != "$VIDEO_NAME" ] && CANDIDATES+=("$VIDEO_NAME")
        local c
        for c in "${CANDIDATES[@]}"; do
            if   [ -f "${DIR_SOURCE}/${c}_depth.npz" ];    then DEPTH_FILE="${DIR_SOURCE}/${c}_depth.npz";    break
            elif [ -f "${DIR_SOURCE}/${c}_depthmap.mp4" ]; then DEPTH_FILE="${DIR_SOURCE}/${c}_depthmap.mp4"; break
            elif [ -f "${DIR_SOURCE}/${c}_depth.mp4" ];    then DEPTH_FILE="${DIR_SOURCE}/${c}_depth.mp4";    break
            fi
        done
        if [ -z "$DEPTH_FILE" ]; then
            echo "⚠️  Keine Tiefendaten gefunden für: $VIDEO_NAME — übersprungen."
            echo "   Gesucht (Basisname: ${CANDIDATES[*]}):"
            for c in "${CANDIDATES[@]}"; do
                echo "     ${DIR_SOURCE}/${c}_depth.npz"
                echo "     ${DIR_SOURCE}/${c}_depthmap.mp4"
                echo "     ${DIR_SOURCE}/${c}_depth.mp4"
            done
            return 1
        fi
    fi
    echo "📎 Tiefendaten: $(basename "$DEPTH_FILE")"

    if [ -z "$OUTPUT_PREFIX" ]; then
        OUTPUT_PREFIX="${DIR_SOURCE}/${BASE_NAME}_stereo"
    fi

    depth2stereo -i "$INPUT_VIDEO" -d "$DEPTH_FILE" -o "$OUTPUT_PREFIX" "${EXTRA_ARGS[@]}"
}

# =================================================================================
# Einzel- oder Batch-Modus
# =================================================================================
INPUT_ARG="${POSITIONAL[0]}"
OUTPUT_PREFIX="${POSITIONAL[1]}"

if [ -z "$INPUT_ARG" ]; then
    echo "❌ Fehler: Videodatei oder Verzeichnis fehlt."
    echo "Nutzung: ./depth2stereo.sh video.mp4 [ausgabe-prefix]"
    echo "         ./depth2stereo.sh verzeichnis/"
    exit 1
fi

if [ -d "$INPUT_ARG" ]; then
    # ── Batch-Modus ──────────────────────────────────────────────────────────
    INPUT_DIR=$(realpath "$INPUT_ARG")

    if [ -n "$DEPTH_OVERRIDE" ]; then
        echo "⚠️  --depth wird im Batch-Modus ignoriert (gilt nur pro Einzeldatei)."
        DEPTH_OVERRIDE=""
    fi

    VIDEO_FILES=()
    while IFS= read -r -d '' f; do
        VIDEO_FILES+=("$f")
    done < <(find "$INPUT_DIR" -maxdepth 1 -type f \( -iname "*.mp4" -o -iname "*.mov" -o -iname "*.mkv" \) -print0 | sort -z)

    # Depthmap-Dateien ausfiltern
    SCENE_FILES=()
    for f in "${VIDEO_FILES[@]}"; do
        name=$(basename "$f")
        [[ "$name" == *_depthmap.mp4 || "$name" == *_depth.mp4 ]] && continue
        SCENE_FILES+=("$f")
    done

    TOTAL=${#SCENE_FILES[@]}
    if [ "$TOTAL" -eq 0 ]; then
        echo "❌ Keine Videodateien (.mp4, .mov, .mkv) in: $INPUT_DIR"
        exit 1
    fi

    echo "📁 Batch-Modus: $TOTAL Videos in $INPUT_DIR"

    DONE=0
    FAILED=0
    for i in "${!SCENE_FILES[@]}"; do
        echo ""
        echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
        echo "[$((i+1))/$TOTAL] $(basename "${SCENE_FILES[$i]}")"
        echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
        if process_video "${SCENE_FILES[$i]}"; then
            DONE=$(( DONE + 1 ))
        else
            FAILED=$(( FAILED + 1 ))
        fi
    done

    echo ""
    echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
    echo "📁 Batch abgeschlossen: $DONE/$TOTAL erfolgreich${FAILED:+, $FAILED übersprungen}."

else
    # ── Einzel-Modus ─────────────────────────────────────────────────────────
    process_video "$INPUT_ARG" "$OUTPUT_PREFIX"
fi
