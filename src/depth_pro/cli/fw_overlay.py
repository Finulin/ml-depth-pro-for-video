#!/usr/bin/env python3
"""Floating-Window-Overlay — transparente Videos, die NUR die Randbalken enthalten.

Für ECHTES stereoskopisches Material, dessen Parallaxe schon im Bild steckt.
Die Balkenbreite wird deshalb nicht aus Divergenz/Konvergenz modelliert (das tun
depth2stereo und floating-window für synthetisches Stereo), sondern aus der
gemessenen Pixel-Disparität abgeleitet, die stereo-depth mit RAFT-Stereo/IGEV
berechnet und über die Sidecar-Datei <tiefe>_disp.json in Pixeln verfügbar macht.

Die Ausgabe ist eine ProRes-4444-Datei mit Alphakanal: schwarze Balken, sonst
vollständig transparent — als Overlay-Spur über den fertigen Stereoclip im
Schnittprogramm.
"""
import argparse
import json
import subprocess
import sys
from pathlib import Path
from typing import Optional, Tuple

import cv2
import numpy as np
from tqdm import tqdm

from depth_pro.cli.floating_window import (
    _DFW_MAX_FRAC,
    _DFW_MAX_FRAC_MAX,
    _DFW_MAX_FRAC_MIN,
    edge_violations_px,
    edge_widths_from_shift,
    find_depth_file,
    find_lr_files,
    get_fps,
)
from depth_pro.cli.videoio import DepthSource, probe_dimensions, probe_frame_count

FORMAT_CHOICES = ["lr", "half-sbs", "full-sbs", "top-bottom"]

#: Von stereo-depth unterstützte Sidecar-Schemaversion.
SIDECAR_VERSION = 1


# ---------------------------------------------------------------------------
# Disparitäts-Skala (Sidecar aus stereo-depth)
# ---------------------------------------------------------------------------

def find_disp_sidecar(depth_path: Path) -> Optional[Path]:
    """Sucht die _disp.json neben der Tiefendatei."""
    candidate = depth_path.with_name(f"{depth_path.stem}_disp.json")
    return candidate if candidate.exists() else None


class DispScale:
    """Rechnet normalisierte Tiefenframes zurück in Pixel-Disparität.

    stereo-depth (--norm-mode fixed) friert die Perzentil-Skala nach den ersten
    Frames ein und legt lo/hi in der Sidecar ab. Damit gilt für den ganzen Clip:

        disp_px = lo + value * (hi - lo)          value = Grauwert in [0,1], nah = hell

    DepthSource liefert bereits invertiert (nah = 0), deshalb hier das
    Zurückdrehen auf die nah = hell-Konvention der Sidecar.

    Die Disparität ist breitenproportional: wurde sie bei einer anderen
    Pro-Auge-Breite gemessen als die Videos haben, wird sie mitskaliert — genau
    wie es stereo-depth in igevpp_wrapper.py beim Hochskalieren selbst tut.
    """

    def __init__(self, data: dict, path: Path):
        """Aus einem bereits gelesenen Sidecar-Dict aufbauen (siehe load())."""
        self.path = path
        self.lo = float(data["disp_lo_px"])
        self.hi = float(data["disp_hi_px"])
        self.eye_width = int(data["eye_width"])
        self.eye_height = int(data["eye_height"])
        self.near = data.get("near", "bright")
        self.clipped_high = float(data.get("clipped_high_fraction", 0.0))

    @classmethod
    def load(cls, path: Path) -> "DispScale":
        """Sidecar lesen und auf Version/Konvention prüfen."""
        data = json.loads(Path(path).read_text())
        version = data.get("version")
        if version != SIDECAR_VERSION:
            raise ValueError(
                f"{path}: Sidecar-Version {version}, erwartet {SIDECAR_VERSION}. "
                f"stereo-depth und dieses Werkzeug passen nicht zusammen."
            )
        if data.get("near", "bright") != "bright":
            raise ValueError(
                f"{path}: near='{data.get('near')}' wird nicht unterstützt — "
                f"erwartet wird die nah = hell-Konvention von stereo-depth."
            )
        return cls(data, Path(path))

    def to_disp_px(self, depth_frame: np.ndarray, W: int, H: int) -> np.ndarray:
        """Ein Frame aus DepthSource.frames() → Disparität in Pixeln der Zielbreite W."""
        value = 1.0 - depth_frame                      # DepthSource invertiert beim Lesen
        disp_px = self.lo + value * (self.hi - self.lo)
        if disp_px.shape != (H, W):
            disp_px = cv2.resize(disp_px, (W, H), interpolation=cv2.INTER_LINEAR)
        if self.eye_width != W:
            disp_px = disp_px * (W / self.eye_width)   # Disparität skaliert mit der Breite
        return disp_px


# ---------------------------------------------------------------------------
# Balkenbreite über die Zeit
# ---------------------------------------------------------------------------

class FwWidthTracker:
    """Balkenbreite je Kante samt zeitlicher Glättung — sofort rein, langsam raus.

    Dieselbe Snap-in/Fade-out-Logik wie floating_window.py und depth2stereo.py:
    ein Balken erscheint im Frame der Verletzung, verschwindet aber erst über
    N Frames, damit die Fensterkante nicht flackert.

    Als eigenes Objekt gebaut, damit die GUI-Vorschau exakt dieselbe Rechnung
    fahren kann wie der Renderlauf.
    """

    def __init__(self, scale: DispScale, convergence_px: float, smoothing: int,
                 max_frac: float = _DFW_MAX_FRAC):
        """Tracker für einen Durchlauf; der Glättungszustand startet bei null.

        max_frac deckelt die Balkenbreite als Anteil der Bildbreite (Standard 7 %).
        """
        self.scale = scale
        self.convergence_px = convergence_px
        self.smoothing = max(1, smoothing)
        self.max_frac = max_frac
        self.smooth_l = 0.0
        self.smooth_r = 0.0
        #: Gedeckelte Rohbreite des letzten Frames, vor der Glättung.
        self.last_raw = (0, 0)
        #: Ungedeckelte Randverletzung des letzten Frames — für die Vorschau.
        self.last_violation = (0.0, 0.0)

    def _smooth(self, raw, prev):
        return raw if raw >= prev else max(raw, prev - prev / self.smoothing)

    def feed(self, depth_frame: np.ndarray, W: int, H: int) -> Tuple[int, int]:
        """Nächstes Tiefenframe verrechnen → geglättete (links, rechts) in Pixeln."""
        disp_px = self.scale.to_disp_px(depth_frame, W, H)
        # Alles vor der Leinwandebene: disp > d0 → positiver Überschuss.
        shift_px = disp_px - self.convergence_px
        self.last_violation = edge_violations_px(shift_px, W)
        raw_l, raw_r = edge_widths_from_shift(shift_px, W, self.max_frac)
        self.last_raw = (raw_l, raw_r)
        self.smooth_l = self._smooth(raw_l, self.smooth_l)
        self.smooth_r = self._smooth(raw_r, self.smooth_r)
        return round(self.smooth_l), round(self.smooth_r)

    def max_bar_px(self, W: int) -> int:
        """Obergrenze der Balkenbreite in Pixeln für diesen Durchlauf."""
        return int(W * self.max_frac)


def max_frac_from_pct(pct: float) -> float:
    """--max-bar-pct (Prozent der Bildbreite) → Anteil, auf den erlaubten Bereich geprüft.

    Nach oben begrenzt, weil ein Balken irgendwann mehr Bild kostet als die
    Randverletzung, die er kaschiert; nach unten, damit die Deckelung nicht
    unter die Mindestbalkenbreite rutscht und jeden Balken verschluckt.
    """
    frac = pct / 100.0
    if not _DFW_MAX_FRAC_MIN <= frac <= _DFW_MAX_FRAC_MAX:
        raise ValueError(
            f"--max-bar-pct {pct} liegt außerhalb von "
            f"{_DFW_MAX_FRAC_MIN * 100:g}…{_DFW_MAX_FRAC_MAX * 100:g} %."
        )
    return frac


# ---------------------------------------------------------------------------
# Ausgabe
# ---------------------------------------------------------------------------

def output_geometry(fmt: str, W: int, H: int) -> Tuple[int, int]:
    """Bildgröße der Overlay-Datei für ein Ausgabeformat (Pro-Auge-Maße W×H)."""
    if fmt == "full-sbs":
        return W * 2, H
    if fmt == "top-bottom":
        return W, H * 2
    return W, H          # lr (je Auge) und half-sbs (Augen auf W/2 gestaucht)


def render_overlay_frame(fw_px_l: int, fw_px_r: int, fmt: str, W: int, H: int) -> np.ndarray:
    """Ein Overlay-Frame als BGRA — schwarze Balken, Rest vollständig transparent.

    Es wird kein Bildinhalt gelesen: die Balken sind reine Rechtecke, der Puffer
    startet auf Null (BGR schwarz, Alpha 0) und nur die Balkenspalten bekommen
    Alpha 255. Der Renderlauf braucht die L/R-Videos deshalb überhaupt nicht.

    Kantenzuordnung wie beim eingebrannten Weg: die linke Kante wird nur im
    LINKEN Auge maskiert, die rechte nur im RECHTEN. Das ergibt zwischen den
    Augen die Disparität x_L - x_R = w > 0, also ein Fenster VOR der Leinwand —
    genau das, was eine Randverletzung auflöst.
    """
    out_w, out_h = output_geometry(fmt, W, H)
    frame = np.zeros((out_h, out_w, 4), dtype=np.uint8)

    if fmt == "half-sbs":
        # Beide Augen auf halbe Breite gestaucht — die Parallaxe und damit die
        # Balkenbreite stauchen sich mit.
        bar_l, bar_r = round(fw_px_l / 2), round(fw_px_r / 2)
        if bar_l > 0:
            frame[:, :bar_l, 3] = 255
        if bar_r > 0:
            frame[:, out_w - bar_r:, 3] = 255
        return frame

    if fmt == "full-sbs":
        if fw_px_l > 0:
            frame[:, :fw_px_l, 3] = 255
        if fw_px_r > 0:
            frame[:, out_w - fw_px_r:, 3] = 255
        return frame

    if fmt == "top-bottom":
        if fw_px_l > 0:
            frame[:H, :fw_px_l, 3] = 255
        if fw_px_r > 0:
            frame[H:, W - fw_px_r:, 3] = 255
        return frame

    raise ValueError(f"render_overlay_frame() deckt '{fmt}' nicht ab")


def render_lr_frames(fw_px_l: int, fw_px_r: int, W: int, H: int):
    """Overlay-Frames für das lr-Format: (linkes Auge, rechtes Auge) als BGRA."""
    left = np.zeros((H, W, 4), dtype=np.uint8)
    right = np.zeros((H, W, 4), dtype=np.uint8)
    if fw_px_l > 0:
        left[:, :fw_px_l, 3] = 255
    if fw_px_r > 0:
        right[:, W - fw_px_r:, 3] = 255
    return left, right


def open_prores_writer(path: str, fps: str, w: int, h: int):
    """ffmpeg-Writer für ProRes 4444 mit Alphakanal (yuva444p10le, .mov)."""
    cmd = [
        "ffmpeg", "-y", "-v", "error",
        "-f", "rawvideo", "-pix_fmt", "bgra",
        "-s", f"{w}x{h}", "-r", fps,
        "-i", "pipe:0",
        "-c:v", "prores_ks", "-profile:v", "4444",
        "-pix_fmt", "yuva444p10le", "-vendor", "apl0",
        "-an",
        path,
    ]
    return subprocess.Popen(cmd, stdin=subprocess.PIPE)


# ---------------------------------------------------------------------------
# Auto-Erkennung
# ---------------------------------------------------------------------------

def base_name_from_left(left_path: Path) -> str:
    """'clip_stereo_L' → 'clip_stereo' (Basis für Tiefensuche und Ausgabenamen)."""
    stem = left_path.stem
    return stem[:-2] if stem.endswith("_L") else stem


def resolve_inputs(args):
    """L/R, Tiefe und Sidecar auflösen (explizit oder automatisch)."""
    if args.left:
        left_path = Path(args.left)
    else:
        raise SystemExit("❌ --left fehlt.")
    if not left_path.exists():
        raise SystemExit(f"❌ Linkes Auge nicht gefunden: {left_path}")

    base_dir = left_path.parent
    name = base_name_from_left(left_path)

    right_path = Path(args.right) if args.right else None
    if right_path is None:
        _, auto_r = find_lr_files(base_dir, name)
        right_path = auto_r
    if not right_path or not right_path.exists():
        raise SystemExit(f"❌ Rechtes Auge nicht gefunden. Erwartet: {base_dir}/{name}_R.mp4")

    depth_path = Path(args.depth) if args.depth else find_depth_file(base_dir, name)
    if not depth_path or not depth_path.exists():
        raise SystemExit(
            f"❌ Tiefenkarte nicht gefunden. Erwartet: {base_dir}/{name}_depth.mp4"
        )

    scale_path = Path(args.disp_scale) if args.disp_scale else find_disp_sidecar(depth_path)
    if not scale_path or not scale_path.exists():
        raise SystemExit(
            f"❌ Keine Disparitäts-Skala neben '{depth_path.name}' gefunden "
            f"(erwartet: {depth_path.stem}_disp.json).\n"
            f"   Dieses Werkzeug misst die Balkenbreite in echten Pixeln und braucht dafür\n"
            f"   den Maßstab, den stereo-depth mit --norm-mode fixed schreibt.\n"
            f"   Tiefenkarte mit aktuellem stereo-depth neu rendern:\n"
            f"     python src/video_pipeline.py --left {left_path.name} "
            f"--right {right_path.name} -o {depth_path.name}"
        )

    return left_path, right_path, depth_path, scale_path


# ---------------------------------------------------------------------------
# Hauptlauf
# ---------------------------------------------------------------------------

def run(args):
    """Overlay-Video(s) rendern."""
    left_path, right_path, depth_path, scale_path = resolve_inputs(args)
    scale = DispScale.load(scale_path)
    max_frac = max_frac_from_pct(args.max_bar_pct)

    W, H = probe_dimensions(str(left_path))
    fps = get_fps(str(left_path), args.fps)

    print(f"🎬 Linkes Auge:   {left_path.name}")
    print(f"🎬 Rechtes Auge:  {right_path.name}")
    print(f"📐 Tiefenkarte:   {depth_path.name}")
    print(f"📏 Skala:         {scale_path.name} → {scale.lo:.2f}…{scale.hi:.2f} px "
          f"@ {scale.eye_width}×{scale.eye_height}")
    if scale.clipped_high > 0.03:
        print(f"⚠️  {scale.clipped_high:.1%} der Pixel sättigen am nahen Ende — die "
              f"Balken können dort zu schmal ausfallen.")
    if (scale.eye_width, scale.eye_height) != (W, H):
        print(f"⚠️  Tiefe wurde bei {scale.eye_width}×{scale.eye_height} gemessen, Videos "
              f"sind {W}×{H} — Disparität wird mit {W / scale.eye_width:.3f} mitskaliert.")

    print(f"📐 Auflösung: {W}×{H} @ {fps} fps | Format: {args.format} | "
          f"d0: {args.convergence_px:.1f} px | Glättung: {args.smoothing} | "
          f"max. Balken: {args.max_bar_pct:g} % = {int(W * max_frac)} px")

    depth_source = DepthSource(depth_path)
    n_left = probe_frame_count(str(left_path))
    n_right = probe_frame_count(str(right_path))
    counts = [n for n in (n_left, n_right, depth_source.n_frames) if n]
    n_frames = min(counts) if counts else 0
    print(f"🎬 {n_frames} gemeinsame Frames (Tiefe wird gestreamt, "
          f"L/R werden nicht gelesen)")

    output_prefix = args.output or str(
        left_path.parent / f"{base_name_from_left(left_path)}_fwoverlay")

    if args.format == "lr":
        out_l = f"{output_prefix}_L.mov"
        out_r = f"{output_prefix}_R.mov"
        writer_l = open_prores_writer(out_l, fps, W, H)
        writer_r = open_prores_writer(out_r, fps, W, H)
        writer = None
        outputs = [out_l, out_r]
    else:
        out_w, out_h = output_geometry(args.format, W, H)
        out_path = f"{output_prefix}_{args.format}.mov"
        writer = open_prores_writer(out_path, fps, out_w, out_h)
        writer_l = writer_r = None
        outputs = [out_path]

    tracker = FwWidthTracker(scale, args.convergence_px, args.smoothing, max_frac)
    max_l = max_r = 0

    print("🔄 Verarbeite Frames...")
    depth_stream = depth_source.frames()
    try:
        for idx, depth in enumerate(tqdm(depth_stream, total=n_frames)):
            if n_frames and idx >= n_frames:
                break
            fw_px_l, fw_px_r = tracker.feed(depth, W, H)
            max_l, max_r = max(max_l, fw_px_l), max(max_r, fw_px_r)
            if args.format == "lr":
                left, right = render_lr_frames(fw_px_l, fw_px_r, W, H)
                writer_l.stdin.write(left.tobytes())
                writer_r.stdin.write(right.tobytes())
            else:
                writer.stdin.write(
                    render_overlay_frame(fw_px_l, fw_px_r, args.format, W, H).tobytes())
    finally:
        depth_stream.close()

    for w in (writer, writer_l, writer_r):
        if w is not None:
            w.stdin.close()
            w.wait()

    cap_px = tracker.max_bar_px(W)
    print(f"📊 Maximale Balkenbreite: links {max_l} px, rechts {max_r} px")
    if max(max_l, max_r) >= cap_px:
        print(f"⚠️  Die Deckelung greift ({cap_px} px = {args.max_bar_pct:g} % der Breite) — "
              f"für stärkere Balken --max-bar-pct erhöhen.")
    if max_l == 0 and max_r == 0:
        print("⚠️  Nirgends ein Balken — d0 liegt vermutlich zu hoch "
              "(alles hinter der Leinwandebene).")
    print("✅ Fertig:\n   " + "\n   ".join(outputs))


def build_parser() -> argparse.ArgumentParser:
    """Argumentparser — auch von der GUI genutzt, damit die Defaults nur einmal stehen."""
    parser = argparse.ArgumentParser(
        description="Floating-Window-Overlay: transparente Videos, die nur die Randbalken "
                    "enthalten (ProRes 4444 mit Alpha) — für echtes Stereomaterial."
    )
    parser.add_argument("-l", "--left", type=str, required=True,
                        help="Linkes Auge (*_L.mp4). Rechtes Auge, Tiefenkarte und "
                             "Skala werden daneben automatisch gesucht.")
    parser.add_argument("-r", "--right", type=str, default=None,
                        help="Rechtes Auge (Standard: auto *_R.mp4)")
    parser.add_argument("-d", "--depth", type=str, default=None,
                        help="Tiefenkarte aus stereo-depth (Standard: auto *_depth.mp4)")
    parser.add_argument("--disp-scale", type=str, default=None,
                        help="Sidecar mit der Disparitäts-Skala "
                             "(Standard: auto <tiefe>_disp.json)")
    parser.add_argument("-o", "--output", type=str, default=None,
                        help="Ausgabe-Prefix ohne Endung (Standard: <basis>_fwoverlay)")
    parser.add_argument("--format", choices=FORMAT_CHOICES, default="lr",
                        help="Ausgabelayout des Overlays (Standard: lr — zwei Dateien). "
                             "Muss zum Stereovideo passen, über das du es legst.")
    parser.add_argument("--convergence-px", type=float, default=0.0,
                        help="Nullparallax-Ebene als Disparitätsversatz in Pixeln "
                             "(Standard: 0.0 = Material ist bereits konvergiert). "
                             "Alles mit disp_px > d0 steht vor der Leinwand. Entspricht "
                             "dem horizontalen Bildversatz (HIT), den du im Schnitt setzt.")
    parser.add_argument("--max-bar-pct", type=float, default=_DFW_MAX_FRAC * 100,
                        help=f"Deckelung der Balkenbreite in Prozent der Bildbreite "
                             f"(Standard: {_DFW_MAX_FRAC * 100:g}). Bei 1920 px je Auge sind "
                             f"das {int(1920 * _DFW_MAX_FRAC)} px. Material mit kräftiger "
                             f"Nahparallaxe braucht mehr, sonst bleibt die Randverletzung "
                             f"trotz Balken stehen. Erlaubt: "
                             f"{_DFW_MAX_FRAC_MIN * 100:g}…{_DFW_MAX_FRAC_MAX * 100:g}.")
    parser.add_argument("--smoothing", type=int, default=12,
                        help="Glättung in Frames: Balken erscheinen sofort, "
                             "gleiten langsam aus (Standard: 12)")
    parser.add_argument("--fps", type=str, default=None,
                        help="FPS überschreiben (Standard: aus dem linken Auge)")
    return parser


def main():
    """Entry point 'fw-overlay'."""
    try:
        run(build_parser().parse_args())
    except (ValueError, OSError) as exc:
        print(f"❌ {exc}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
