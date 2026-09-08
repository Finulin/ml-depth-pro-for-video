#!/usr/bin/env python3
"""Floating Window — schwarze Randbalken auf vorhandene L/R-Stereovideos anwenden.

Verhindert "Window Violations": Vordergrundobjekte, die optisch durch den
Bildschirmrand brechen. Die Balkenbreite wird pro Frame aus der Tiefenkarte
berechnet und zeitlich geglättet (sofort rein, langsam raus).
"""
import argparse
import subprocess
import sys
from pathlib import Path
from typing import Optional, Tuple

import cv2
import numpy as np
from tqdm import tqdm

from depth_pro.cli.videoio import (
    DepthSource,
    probe_dimensions,
    probe_fps_str,
    probe_frame_count,
    rgb_frame_stream,
)


# ---------------------------------------------------------------------------
# I/O helpers (Streaming-Reader siehe videoio.py)
# ---------------------------------------------------------------------------

def get_fps(video_path: str, override: str = None) -> str:
    if override:
        return override
    return probe_fps_str(video_path)


def open_ffmpeg_writer(path: str, fps: str, w: int, h: int):
    cmd = [
        "ffmpeg", "-y", "-v", "error",
        "-f", "rawvideo", "-pix_fmt", "bgr24",
        "-s", f"{w}x{h}", "-r", fps,
        "-i", "pipe:0",
        "-c:v", "libx264", "-crf", "18", "-pix_fmt", "yuv420p",
        path
    ]
    return subprocess.Popen(cmd, stdin=subprocess.PIPE)


# ---------------------------------------------------------------------------
# Anaglyph (analog zu depth2stereo.py)
# ---------------------------------------------------------------------------

def make_anaglyph(left_bgr: np.ndarray, right_bgr: np.ndarray, method: str) -> np.ndarray:
    L = cv2.cvtColor(left_bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    R = cv2.cvtColor(right_bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0

    if method == "color":
        out = np.stack([L[:, :, 0], R[:, :, 1], R[:, :, 2]], axis=2)
    elif method == "half-color":
        Lg = 0.299 * L[:, :, 0] + 0.587 * L[:, :, 1] + 0.114 * L[:, :, 2]
        out = np.stack([Lg, R[:, :, 1], R[:, :, 2]], axis=2)
    elif method == "gray":
        Lg = 0.299 * L[:, :, 0] + 0.587 * L[:, :, 1] + 0.114 * L[:, :, 2]
        Rg = 0.299 * R[:, :, 0] + 0.587 * R[:, :, 1] + 0.114 * R[:, :, 2]
        out = np.stack([Lg, Rg, Rg], axis=2)
    elif method == "dubois":
        lm = np.array([[ 0.456100,  0.500484,  0.176381],
                       [-0.040082, -0.037825, -0.015797],
                       [-0.015216, -0.020597, -0.005469]], dtype=np.float32)
        rm = np.array([[-0.043471, -0.087939, -0.001555],
                       [ 0.378476,  0.733640, -0.018450],
                       [-0.072153, -0.112961,  1.226400]], dtype=np.float32)
        H, W = L.shape[:2]
        out = (L.reshape(-1, 3) @ lm.T + R.reshape(-1, 3) @ rm.T).reshape(H, W, 3)
    elif method == "amber-blue":
        out = np.stack([L[:, :, 0], L[:, :, 1], R[:, :, 2]], axis=2)
    elif method == "wimmer":
        out = np.stack([L[:, :, 1] * 0.7 + L[:, :, 2] * 0.3, R[:, :, 1], R[:, :, 2]], axis=2)
    else:
        raise ValueError(f"Unbekannte Anaglyphen-Methode: {method}")

    out = np.clip(out, 0.0, 1.0)
    out = (out * 255).astype(np.uint8)
    return cv2.cvtColor(out, cv2.COLOR_RGB2BGR)


# ---------------------------------------------------------------------------
# Floating Window Berechnung
# ---------------------------------------------------------------------------

_DFW_MIN_PX   = 2    # Mindestbalkenbreite in Pixeln — unterhalb kein Balken (Mikroflimmern vermeiden)
_DFW_MAX_FRAC = 0.07  # Voreingestellte maximale Balkenbreite: 7 % der Bildbreite

#: Erlaubter Bereich für eine abweichende Deckelung (--max-bar-pct).
#: 1.0 = Balken darf so breit werden wie das Bild, also praktisch keine Deckelung.
_DFW_MAX_FRAC_MIN = 0.005
_DFW_MAX_FRAC_MAX = 1.0

#: Ab hier gilt die Deckelung als abgeschaltet (nur noch für Meldungen relevant).
_DFW_MAX_FRAC_OFF = 1.0


def max_frac_from_pct(pct: float) -> float:
    """--max-bar-pct (Prozent der Bildbreite) → Anteil, auf den erlaubten Bereich geprüft.

    Wozu die Deckelung überhaupt da ist: die Balkenbreite folgt der gemessenen
    Randparallaxe, und die kann bei kaputten oder extrem nahen Tiefenwerten am
    Bildrand sehr groß werden. Ohne Obergrenze würde ein einzelnes fehlerhaftes
    Frame das halbe Bild schwarz ziehen — der Balken kostet dann mehr Bild, als
    die Fensterverletzung wert war, und er springt sichtbar. 7 % ist der Wert,
    ab dem das erfahrungsgemäß auffällt; er ist keine physikalische Grenze.

    Wer weiß, dass sein Material die Balken wirklich braucht, setzt den Wert
    hoch oder auf 100 (= keine wirksame Deckelung, der Balken folgt dann
    ungebremst der gemessenen Verletzung).
    """
    frac = pct / 100.0
    if not _DFW_MAX_FRAC_MIN <= frac <= _DFW_MAX_FRAC_MAX:
        raise ValueError(
            f"--max-bar-pct {pct} liegt außerhalb von "
            f"{_DFW_MAX_FRAC_MIN * 100:g}…{_DFW_MAX_FRAC_MAX * 100:g} %."
        )
    return frac


def describe_max_bar(max_frac: float, W: int) -> str:
    """Deckelung als Klartext für Log und GUI: '7 % = 134 px' oder 'aus'."""
    if max_frac >= _DFW_MAX_FRAC_OFF:
        return "aus"
    return f"{max_frac * 100:g} % = {int(W * max_frac)} px"


def edge_violations_px(shift_px: np.ndarray, W: int) -> Tuple[float, float]:
    """Randverletzung je Bildkante (links, rechts) in Pixeln — UNGEDECKELT.

    shift_px ist die Parallaxe relativ zur Nullparallax-Ebene:
      positiv → Pixel springt aus dem Schirm (window violation möglich)
      negativ → Pixel liegt hinter dem Schirm (kein Problem)

    Randband (max(16, W/40)): 95. Perzentil der positiven Shifts
    → robust gegen Einzelausreißer im Tiefenbild, reagiert aber auf
      einen echten nahenden Rand-Objekt-Bereich.

    Beide Kanten werden unabhängig bewertet: Liegt nur an einer Bildkante eine
    Verletzung vor, bleibt die andere Kante (und damit das andere Auge) balkenfrei.

    Der Rohwert ist getrennt abrufbar, damit die GUI-Vorschau zeigen kann, wenn
    die Deckelung in edge_widths_from_shift() greift.
    """
    edge_band = max(16, W // 40)

    def edge_violation(strip):
        pos = strip[strip > 0]
        if len(pos) < 5:
            return 0.0
        return float(np.percentile(pos, 95))

    return (edge_violation(shift_px[:, :edge_band].ravel()),
            edge_violation(shift_px[:, -edge_band:].ravel()))


def edge_widths_from_shift(shift_px: np.ndarray, W: int,
                           max_frac: float = _DFW_MAX_FRAC) -> Tuple[int, int]:
    """Balkenbreite je Bildkante GETRENNT (links, rechts) aus einer Shift-Karte in Pixeln.

    Wie edge_violations_px(), zusätzlich auf [_DFW_MIN_PX, W * max_frac]
    gestutzt: darunter kein Balken (Mikroflimmern), darüber würde der Balken mehr
    Bild kosten als die Verletzung wert ist.

    max_frac ist die Obergrenze als Anteil der Bildbreite (Standard 7 %). Material
    mit kräftiger Nahparallaxe braucht mehr, sonst bleibt die Randverletzung trotz
    Balken stehen; fw-overlay macht den Wert über --max-bar-pct einstellbar.

    Woher shift_px kommt, ist dieser Funktion egal — compute_fw_edge_widths()
    synthetisiert es aus Divergenz/Konvergenz, fw_overlay.py misst es aus der
    Pixel-Disparität echten Stereomaterials.
    """
    max_px = max(_DFW_MIN_PX, int(W * max_frac))

    def to_px(violation_px):
        if violation_px < _DFW_MIN_PX:
            return 0
        return min(round(violation_px), max_px)

    left_raw, right_raw = edge_violations_px(shift_px, W)
    return to_px(left_raw), to_px(right_raw)


def compute_fw_edge_widths(depth: np.ndarray, divergence_pct: float,
                           convergence: float, W: int,
                           max_frac: float = _DFW_MAX_FRAC) -> Tuple[int, int]:
    """FW-Balkenbreite je Kante für SYNTHETISCHES Stereo (depth2stereo, floating-window).

    Die Parallaxe existiert hier noch nicht — sie wird aus der normalisierten
    Tiefe und der gewünschten Divergenz erzeugt:

      shift_px = (depth - convergence) * divergence_pct * 0.01 * W

    Für echtes Stereomaterial, dessen Parallaxe schon im Bild steckt, siehe
    fw_overlay.py: dort wird shift_px gemessen statt modelliert.
    """
    max_shift_px = divergence_pct * 0.01 * W
    return edge_widths_from_shift((depth - convergence) * max_shift_px, W, max_frac)


def compute_fw_width(depth: np.ndarray, divergence_pct: float,
                     convergence: float, W: int,
                     max_frac: float = _DFW_MAX_FRAC) -> int:
    """Maximale FW-Balkenbreite über beide Kanten (symmetrische Variante).

    Beibehalten für Rückwärtskompatibilität; für getrennte Kanten siehe
    compute_fw_edge_widths().
    """
    left_px, right_px = compute_fw_edge_widths(depth, divergence_pct, convergence, W, max_frac)
    return max(left_px, right_px)


# ---------------------------------------------------------------------------
# Auto-Erkennung
# ---------------------------------------------------------------------------

def find_depth_file(base_dir: Path, name: str) -> Optional[Path]:
    for suffix in [f"{name}_depth.npz", f"{name}_depthmap.mp4", f"{name}_depth.mp4"]:
        p = base_dir / suffix
        if p.exists():
            return p
    return None


def find_lr_files(base_dir: Path, name: str) -> Tuple[Optional[Path], Optional[Path]]:
    # 1. Exakter Treffer
    exact_l = base_dir / f"{name}_L.mp4"
    exact_r = base_dir / f"{name}_R.mp4"
    if exact_l.exists() and exact_r.exists():
        return exact_l, exact_r
    # 2. Glob mit Infix (z.B. name_stereo_L.mp4)
    l_matches = [p for p in sorted(base_dir.glob(f"{name}*_L.mp4"))
                 if "_depth" not in p.name and "_depthmap" not in p.name]
    r_matches = [p for p in sorted(base_dir.glob(f"{name}*_R.mp4"))
                 if "_depth" not in p.name and "_depthmap" not in p.name]
    return (l_matches[0] if l_matches else None,
            r_matches[0] if r_matches else None)


# ---------------------------------------------------------------------------
# Main pipeline
# ---------------------------------------------------------------------------

def run(args):
    video_path = Path(args.video)
    base_dir = video_path.parent
    name = video_path.stem

    # L/R auto-erkennen
    left_path = Path(args.left) if args.left else None
    right_path = Path(args.right) if args.right else None
    if left_path is None or right_path is None:
        auto_l, auto_r = find_lr_files(base_dir, name)
        if left_path is None:
            left_path = auto_l
        if right_path is None:
            right_path = auto_r
    if not left_path or not left_path.exists():
        print(f"❌ Linkes Auge nicht gefunden. Erwartet: {base_dir}/{name}_L.mp4", file=sys.stderr)
        sys.exit(1)
    if not right_path or not right_path.exists():
        print(f"❌ Rechtes Auge nicht gefunden. Erwartet: {base_dir}/{name}_R.mp4", file=sys.stderr)
        sys.exit(1)

    # Depth auto-erkennen
    depth_path = Path(args.depth) if args.depth else find_depth_file(base_dir, name)
    has_depth = depth_path is not None and depth_path.exists()

    output_prefix = args.output or str(base_dir / f"{name}_fw")
    fmt = args.format

    print(f"🎬 Linkes Auge:   {left_path.name}")
    print(f"🎬 Rechtes Auge:  {right_path.name}")
    if has_depth:
        print(f"📐 Tiefenkarte:   {depth_path.name}")
    else:
        print("⚠️  Keine Tiefenkarte — fixer FW-Wert aus Divergenz/Konvergenz")

    W, H = probe_dimensions(str(left_path))
    fps = get_fps(str(left_path), args.fps)
    print(f"📐 Auflösung: {W}×{H} @ {fps} fps")

    n_left = probe_frame_count(str(left_path))
    n_right = probe_frame_count(str(right_path))
    n_frames = min(n_left, n_right) if n_left and n_right else max(n_left, n_right)
    print(f"🎬 {n_frames} gemeinsame Frames (L/R und Tiefe werden gestreamt)")

    depth_source = None
    if has_depth:
        print("📂 Öffne Tiefendaten...")
        depth_source = DepthSource(depth_path)
        print(f"   -> {depth_source.n_frames} Depth-Frames")

    # Writer öffnen
    if fmt == "lr":
        out_l = output_prefix + "_L.mp4"
        out_r = output_prefix + "_R.mp4"
        writer_l = open_ffmpeg_writer(out_l, fps, W, H)
        writer_r = open_ffmpeg_writer(out_r, fps, W, H)
        writer = None
    else:
        out_path = output_prefix + f"_{fmt}.mp4"
        writer = open_ffmpeg_writer(out_path, fps, W, H)
        writer_l = writer_r = None

    fw_smooth_l = 0.0
    fw_smooth_r = 0.0
    smoothing = max(1, args.smoothing)

    def _smooth(raw, prev):
        # Zeitliche Glättung: sofort rein (snap), langsam raus (fade über N Frames)
        return raw if raw >= prev else max(raw, prev - prev / smoothing)

    print("🔄 Verarbeite Frames...")
    # Alle drei Quellen laufen im Gleichschritt; zip() endet mit dem kürzeren L/R-Strom,
    # die Tiefe wird separat nachgezogen (sie darf kürzer sein → dann keine Balken mehr).
    left_stream = rgb_frame_stream(str(left_path), W, H)
    right_stream = rgb_frame_stream(str(right_path), W, H)
    depth_stream = depth_source.frames() if depth_source is not None else None
    try:
        for left_in, right_in in tqdm(zip(left_stream, right_stream), total=n_frames):
            left = left_in.copy()
            right = right_in.copy()

            depth = next(depth_stream, None) if depth_stream is not None else None

            # FW-Breite je Kante getrennt berechnen (in Pixeln, 0 = kein Balken):
            # nur das Auge mit Randverletzung bekommt einen Balken.
            if depth is not None:
                # DepthSource liefert: weiße Pixel→0.0, schwarze→1.0 (Invertierung beim Lesen)
                # video2depth.sh: weiß=nah → gelesen nah=0.0 → für FW-Rechnung auf nah=1.0 bringen
                # depth_near='white' (Standard/video2depth.sh): Invertierung nötig
                # depth_near='black': schwarz=nah → gelesen nah=1.0 → keine Invertierung nötig
                if args.depth_near == "white":
                    depth = 1.0 - depth
                if depth.shape != (H, W):
                    depth = cv2.resize(depth, (W, H), interpolation=cv2.INTER_LINEAR)
                fw_raw_l, fw_raw_r = compute_fw_edge_widths(
                    depth, args.divergence, args.convergence, W)
            else:
                fw_raw_l = fw_raw_r = 0.0

            fw_smooth_l = _smooth(fw_raw_l, fw_smooth_l)
            fw_smooth_r = _smooth(fw_raw_r, fw_smooth_r)

            fw_px_l = round(fw_smooth_l)
            fw_px_r = round(fw_smooth_r)

            # Balken setzen — linke Kante ins linke Auge, rechte Kante ins rechte Auge
            if fw_px_l > 0:
                left[:, :fw_px_l] = 0
            if fw_px_r > 0:
                right[:, W - fw_px_r:] = 0

            if fmt == "lr":
                writer_l.stdin.write(left.tobytes())
                writer_r.stdin.write(right.tobytes())
            else:
                frame = make_anaglyph(left, right, args.anaglyph_method)
                writer.stdin.write(frame.tobytes())
    finally:
        # Endet ein Strom früher, würde der ffmpeg-Prozess des längeren sonst
        # an der vollen Pipe hängen bleiben.
        left_stream.close()
        right_stream.close()
        if depth_stream is not None:
            depth_stream.close()

    if fmt == "lr":
        writer_l.stdin.close()
        writer_l.wait()
        writer_r.stdin.close()
        writer_r.wait()
        print(f"✅ Fertig:\n   {out_l}\n   {out_r}")
    else:
        writer.stdin.close()
        writer.wait()
        print(f"✅ Fertig: {out_path}")


def main():
    parser = argparse.ArgumentParser(
        description="Floating Window: schwarze Randbalken auf L/R-Stereovideos anwenden."
    )
    parser.add_argument("-i", "--video", type=Path, required=True,
                        help="RGB-Quellvideo (Basis für Namens-Ableitung)")
    parser.add_argument("-l", "--left", type=str, default=None,
                        help="Linkes Auge (Standard: auto *_L.mp4)")
    parser.add_argument("-r", "--right", type=str, default=None,
                        help="Rechtes Auge (Standard: auto *_R.mp4)")
    parser.add_argument("-d", "--depth", type=str, default=None,
                        help="Tiefendaten npz/mp4 (Standard: auto *_depth.npz / *_depth.mp4)")
    parser.add_argument("-o", "--output", type=str, default=None,
                        help="Ausgabe-Prefix ohne Endung (Standard: <video>_fw)")
    parser.add_argument("--format", choices=["anaglyph", "lr"], default="anaglyph",
                        help="Ausgabeformat: anaglyph oder lr (Standard: anaglyph)")
    parser.add_argument("--anaglyph-method",
                        choices=["dubois", "color", "half-color", "gray", "amber-blue", "wimmer"],
                        default="dubois",
                        help="Anaglyphen-Methode (Standard: dubois)")
    parser.add_argument("--divergence", type=float, default=3.0,
                        help="Maximaler Parallaxbetrag in %% der Bildbreite (Standard: 3.0)")
    parser.add_argument("--convergence", type=float, default=0.5,
                        help="Nullparallax-Ebene 0.0–1.0 (Standard: 0.5). Fester Wert für "
                             "den ganzen Clip.\n"
                             "ACHTUNG bei Videos aus 'depth2stereo --convergence-mode sod_v1': "
                             "dort liegt die Ebene pro Frame woanders, und dieses Werkzeug kann "
                             "das nicht wissen — die Balken passten dann nicht zur tatsächlichen "
                             "Parallaxe. Für solche Clips stattdessen 'depth2stereo "
                             "--floating-window' verwenden, das die frameweise Ebene kennt.")
    parser.add_argument("--depth-near", choices=["white", "black"], default="white",
                        help="Welcher Tonwert bedeutet 'nah' in der Tiefenkarte (Standard: white)")
    parser.add_argument("--smoothing", type=int, default=12,
                        help="Glättung in Frames: Balken erscheinen sofort, "
                             "gleiten langsam aus (Standard: 12)")
    parser.add_argument("--fps", type=str, default=None,
                        help="FPS überschreiben (Standard: aus Quellvideo)")
    run(parser.parse_args())


if __name__ == "__main__":
    main()
