#!/usr/bin/env python3
"""Einfache tkinter-Oberfläche für depth2stereo.sh"""

import json
import os
import re
import signal
import subprocess
import sys
import threading
import time
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, ttk

SCRIPT = Path(__file__).parent / "depth2stereo.sh"

# Zuletzt eingestellte Parameter (ohne Video-/Tiefenpfad); löschen = Standardwerte
SETTINGS_FILE = Path.home() / ".config" / "depth-pro-for-video" / "depth2stereo_gui.json"

# Deckelung der Floating-Window-Balkenbreite in Prozent der Bildbreite.
# Die Werte gehören zu floating_window.py; diese GUI baut aber nur eine
# Kommandozeile und darf das Paket nicht zwingend brauchen (sie läuft oft unter
# der Anaconda-Basis-Env). Deshalb Literale mit optionalem Abgleich.
DEFAULT_MAX_BAR_PCT = 7.0
MAX_BAR_PCT_MIN = 0.5
MAX_BAR_PCT_MAX = 100.0
try:
    sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))
    from depth_pro.cli.floating_window import (
        _DFW_MAX_FRAC,
        _DFW_MAX_FRAC_MAX,
        _DFW_MAX_FRAC_MIN,
    )

    # round(): 0.07 * 100 ergibt 7.000000000000001 und stünde so in der Spinbox.
    DEFAULT_MAX_BAR_PCT = round(_DFW_MAX_FRAC * 100, 3)
    MAX_BAR_PCT_MIN = round(_DFW_MAX_FRAC_MIN * 100, 3)
    MAX_BAR_PCT_MAX = round(_DFW_MAX_FRAC_MAX * 100, 3)
except ImportError:                                          # pragma: no cover
    pass

# Fortschrittsmarken in der Ausgabe von depth2stereo.sh / depth2stereo.py.
# tqdm schreibt zwar mit \r, Python uebersetzt das im Textmodus aber zu \n —
# jede Aktualisierung kommt daher als eigene Zeile an.
RE_TQDM = re.compile(r"^\s*\d+%\|.*\|\s*(\d+)/(\d+)\s*\[")       # ' 12%|█▏  | 3/26 [00:00<...'
RE_BATCH_TOTAL = re.compile(r"Batch-Modus:\s*(\d+)\s*Videos")     # '📁 Batch-Modus: 12 Videos in …'
RE_BATCH_FILE = re.compile(r"^\[(\d+)/(\d+)\]\s*(.*)$")           # '[3/12] clip.mp4'
RE_FILE_DONE = re.compile(r"^✅ Fertig")


def _probe_frame_count(path: Path):
    """Frameanzahl eines Videos, oder None. Erst Container-Metadaten, dann Dauer x FPS."""
    try:
        out = subprocess.run(
            ["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
             "stream=nb_frames,r_frame_rate,duration", "-of", "default=nw=1:nk=1", str(path)],
            capture_output=True, text=True, timeout=20,
        ).stdout.split()
    except (OSError, subprocess.SubprocessError):
        return None

    vals = {}
    for i, key in enumerate(("nb_frames", "r_frame_rate", "duration")):
        if i < len(out):
            vals[key] = out[i]
    # ffprobe gibt die Felder in Deklarationsreihenfolge des Streams aus, die je nach
    # Container abweicht — daher robust ueber alle Werte suchen statt fest indizieren.
    frames = fps = duration = None
    for v in out:
        if "/" in v:
            try:
                num, den = v.split("/")
                fps = float(num) / float(den) if float(den) else None
            except ValueError:
                pass
        elif v.isdigit():
            frames = frames or int(v)
        else:
            try:
                duration = duration or float(v)
            except ValueError:
                pass
    if frames:
        return frames
    if fps and duration:
        return int(round(fps * duration))
    return None


def _batch_video_files(directory: Path):
    """Videodateien wie depth2stereo.sh sie im Batch auswaehlt (Depthmaps gefiltert)."""
    files = [p for p in directory.iterdir()
             if p.is_file() and p.suffix.lower() in (".mp4", ".mov", ".mkv")]
    files = [p for p in files
             if not (p.name.endswith("_depthmap.mp4") or p.name.endswith("_depth.mp4"))]
    return sorted(files, key=lambda p: str(p))


def _format_duration(seconds: float) -> str:
    """Restzeit kompakt und lesbar: '2 h 05 min', '3 min 20 s', '45 s'."""
    seconds = max(0, int(round(seconds)))
    if seconds >= 3600:
        return f"{seconds // 3600} h {(seconds % 3600) // 60:02d} min"
    if seconds >= 60:
        return f"{seconds // 60} min {seconds % 60:02d} s"
    return f"{seconds} s"

INPAINTING_CHOICES = ["geometric", "none", "lama",
                      "row_flow", "row_flow_v3_sym",
                      "mlbw_l2", "mlbw_l2s", "mlbw_l4", "mlbw_l4s", "monobw",
                      "forward_inpaint", "mlbw_inpaint", "monobw_inpaint"]
FORMAT_CHOICES = ["half-sbs", "full-sbs", "top-bottom", "anaglyph", "lr"]
ANAGLYPH_CHOICES = ["dubois", "half-color", "color", "gray", "amber-blue", "wimmer"]
SYNTHETIC_CHOICES = ["both", "right", "left"]
DEPTH_NEAR_CHOICES = ["white", "black"]
NORM_MODE_CHOICES = ["global", "none"]
CONVERGENCE_MODE_CHOICES = ["constant", "sod_v1"]

ML_INPAINT_METHODS = {"forward_inpaint", "mlbw_inpaint", "monobw_inpaint"}
# Overlap-Frames der Video-Inpaint-Modelle; 3 ist iw3s Standard (kein Flag nötig)
OVERLAP_CHOICES = ["0", "1", "2", "3", "4", "5"]
OVERLAP_DEFAULT = 3
# Methoden, die es bisher nur auf dem nunif-dev-Zweig gibt — für sie wird
# --nunif-ref dev gesetzt, wenn im Feld "nunif-Ref" nichts anderes steht.
NUNIF_DEV_METHODS = {"monobw", "monobw_inpaint"}
# Hinweis, wenn ein Zahlenfeld gerade leer ist oder keine Zahl enthält
INVALID_NUMBER_HINT = "Zahlenfeld leer oder ungültig (Dezimalpunkt statt Komma verwenden)"

REFLECT_PAD_CHOICES = ["0", "0.03125", "0.0625", "0.09375", "0.125",
                       "0.15625", "0.1875", "0.21875", "0.25"]

# Gespeicherte Parameter: Attributname -> erlaubte Werte. Liste = Auswahl,
# Tupel = Zahlenbereich (min, max), bool/str = beliebiger Wert dieses Typs.
# Was beim Laden nicht passt (z. B. eine entfernte Methode), bleibt auf Standard.
SETTINGS = {
    "batch_mode": bool,
    "depth_near_var": DEPTH_NEAR_CHOICES,
    "inpainting_var": INPAINTING_CHOICES,
    "synthetic_var": SYNTHETIC_CHOICES,
    "divergence_var": (0.0, 6.0),
    "convergence_var": (0.0, 1.0),
    "norm_mode_var": NORM_MODE_CHOICES,
    "convergence_mode_var": CONVERGENCE_MODE_CHOICES,
    "convergence_ema_var": (0.0, 0.99),
    "edge_dilation_var": (0, 30),
    "reflect_pad_frac_var": REFLECT_PAD_CHOICES,
    "max_width_var": str,
    "nunif_ref_var": str,
    "inner_dilation_var": (0, 30),
    "outer_dilation_var": (0, 30),
    "inpaint_model_var": str,
    "overlap_var": OVERLAP_CHOICES,
    "format_var": FORMAT_CHOICES,
    "anaglyph_var": ANAGLYPH_CHOICES,
    "floating_window_var": bool,
    "fw_smoothing_var": (1, 120),
    "max_bar_var": (MAX_BAR_PCT_MIN, MAX_BAR_PCT_MAX),
    "max_bar_off_var": bool,
}


def _setting_valid(value, allowed):
    """Prüft einen geladenen Wert gegen seinen Eintrag in SETTINGS."""
    if isinstance(allowed, list):
        return value in allowed
    if isinstance(allowed, tuple):
        return (isinstance(value, (int, float)) and not isinstance(value, bool)
                and allowed[0] <= value <= allowed[1])
    return isinstance(value, allowed)


def _terminate_process_tree(proc):
    """Beendet den Prozess samt Kind-Prozessen (Shell → conda-Python → ffmpeg).

    Adressiert die gesamte Prozessgruppe (POSIX; das Kind wird via
    start_new_session=True zum Gruppenleiter) und eskaliert nach kurzem Timeout
    von SIGTERM auf SIGKILL. Fällt notfalls auf proc.send_signal zurück.
    """
    try:
        pgid = os.getpgid(proc.pid)
    except (AttributeError, ProcessLookupError, OSError):
        pgid = None

    def _sig(sig):
        try:
            if pgid is not None:
                os.killpg(pgid, sig)
            else:
                proc.send_signal(sig)
        except (ProcessLookupError, OSError):
            pass

    _sig(signal.SIGTERM)
    try:
        proc.wait(timeout=5)
    except subprocess.TimeoutExpired:
        _sig(signal.SIGKILL)


class Depth2StereoGUI(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("depth2stereo")
        self.proc = None
        self._cancelled = False
        self._build_ui()
        self._load_settings()
        self._on_format_change()
        self._on_inpainting_change()
        self._on_convergence_mode_change()
        self._on_floating_window_change()
        self._reset_progress()
        self.progress_text_var.set("Bereit.")
        self._on_mode_change()
        # Fenstergröße erst NACH dem UI-Aufbau festlegen. Wird die Breite vorab per
        # resizable(width=False) fixiert, übernimmt das Fenster auf macOS seine
        # winzige Startbreite und wächst nicht mehr mit dem Inhalt (Fenster
        # erscheint als schmaler Streifen) — insbesondere wenn die angeforderte
        # Höhe den Bildschirm übersteigt. Deshalb: Geometrie setzen (Höhe auf
        # Bildschirm begrenzen), danach Breite fixieren.
        self.update_idletasks()
        width = self.winfo_reqwidth()
        height = min(self.winfo_reqheight(), self.winfo_screenheight() - 120)
        self.geometry(f"{width}x{height}")
        self.resizable(False, True)
        self.protocol("WM_DELETE_WINDOW", self._on_close)
        if self.tk.call("tk", "windowingsystem") == "aqua":
            # Cmd+Q beendet Tk sonst direkt, an _on_close vorbei.
            self.createcommand("tk::mac::Quit", self._on_close)
        # Strg+C im Terminal: Tk bringt auf macOS einen eigenen Handler mit, der den
        # Prozess sofort beendet. Erst nach dem Tk-Start ersetzbar.
        signal.signal(signal.SIGINT, lambda *_: self._on_close())
        self._poll_signals()

    # ── UI aufbauen ──────────────────────────────────────────────────────────

    def _build_ui(self):
        pad = {"padx": 8, "pady": 4}
        self.columnconfigure(0, weight=1)
        self.columnconfigure(1, weight=1)

        # ── Modus + Eingabe (volle Breite, beide Spalten) ──
        input_frame = ttk.LabelFrame(self, text="Eingabe")
        input_frame.grid(row=0, column=0, columnspan=2, sticky="ew", **pad)
        input_frame.columnconfigure(1, weight=1)

        self.batch_mode = tk.BooleanVar(value=False)
        mode_frame = ttk.Frame(input_frame)
        mode_frame.grid(row=0, column=0, columnspan=3, sticky="w", padx=8, pady=(6, 2))
        ttk.Radiobutton(mode_frame, text="Einzeldatei", variable=self.batch_mode,
                        value=False, command=self._on_mode_change).pack(side="left", padx=(0, 16))
        ttk.Radiobutton(mode_frame, text="Verzeichnis (Batch)", variable=self.batch_mode,
                        value=True, command=self._on_mode_change).pack(side="left")

        self.input_label = ttk.Label(input_frame, text="Videodatei:")
        self.input_label.grid(row=1, column=0, sticky="w", **pad)
        self.input_var = tk.StringVar()
        self.input_var.trace_add("write", lambda *_: self._update_command())
        self.input_entry = ttk.Entry(input_frame, textvariable=self.input_var, width=55)
        self.input_entry.grid(row=1, column=1, sticky="ew", **pad)
        self.browse_btn = ttk.Button(input_frame, text="…", width=3,
                                     command=self._browse)
        self.browse_btn.grid(row=1, column=2, **pad)

        self.depth_label = ttk.Label(input_frame, text="Depthmap (optional):")
        self.depth_label.grid(row=2, column=0, sticky="w", **pad)
        self.depth_var = tk.StringVar()
        self.depth_var.trace_add("write", lambda *_: self._update_command())
        self.depth_entry = ttk.Entry(input_frame, textvariable=self.depth_var, width=55)
        self.depth_entry.grid(row=2, column=1, sticky="ew", **pad)
        self.depth_browse_btn = ttk.Button(input_frame, text="…", width=3,
                                           command=self._browse_depth)
        self.depth_browse_btn.grid(row=2, column=2, **pad)

        # ── Zwei Spalten für die Parameter-Panels (reduziert die Fensterhöhe) ──
        left_col = ttk.Frame(self)
        left_col.grid(row=1, column=0, sticky="new", **pad)
        left_col.columnconfigure(0, weight=1)
        right_col = ttk.Frame(self)
        right_col.grid(row=1, column=1, sticky="new", **pad)
        right_col.columnconfigure(0, weight=1)

        # ── Stereo-Parameter (links) ──
        stereo = ttk.LabelFrame(left_col, text="Stereo")
        stereo.grid(row=0, column=0, sticky="ew")
        stereo.columnconfigure(1, weight=1)

        # Ganz oben, weil die Tiefenkonvention der Quelle festlegt, wie alle
        # folgenden Parameter überhaupt zu lesen sind.
        self.depth_near_var = tk.StringVar(value="white")
        self.depth_near_var.trace_add("write", lambda *_: self._update_command())
        self._row(stereo, 0, "Tiefe: hell = nah:", ttk.Combobox,
                  dict(textvariable=self.depth_near_var, values=DEPTH_NEAR_CHOICES,
                       state="readonly", width=22))

        self.inpainting_var = tk.StringVar(value="mlbw_inpaint")
        self.inpainting_var.trace_add("write", lambda *_: (self._on_inpainting_change(),
                                                            self._update_command()))
        self._row(stereo, 1, "Inpainting:", ttk.Combobox,
                  dict(textvariable=self.inpainting_var, values=INPAINTING_CHOICES,
                       state="readonly", width=22))

        self.synthetic_var = tk.StringVar(value="right")
        self.synthetic_var.trace_add("write", lambda *_: self._update_command())
        self._row(stereo, 2, "Synthetisches Auge:", ttk.Combobox,
                  dict(textvariable=self.synthetic_var, values=SYNTHETIC_CHOICES,
                       state="readonly", width=22))

        self.divergence_var = tk.DoubleVar(value=1.5)
        self.divergence_var.trace_add("write", lambda *_: self._update_command())
        self._slider_row(stereo, 3, "Divergenz (%):", self.divergence_var,
                         from_=0.0, to=6.0, resolution=0.1)

        self.convergence_var = tk.DoubleVar(value=0.5)
        self.convergence_var.trace_add("write", lambda *_: self._update_command())
        self._slider_row(stereo, 4, "Konvergenz (0–1):", self.convergence_var,
                         from_=0.0, to=1.0, resolution=0.05)

        # Steht vor dem Konvergenz-Modus, weil die Normalisierung die Skala festlegt,
        # in der der Konvergenzwert überhaupt erst eine Bedeutung hat.
        self.norm_mode_var = tk.StringVar(value="global")
        self.norm_mode_var.trace_add("write", lambda *_: self._update_command())
        self._row(stereo, 5, "Tiefen-Normalisierung:", ttk.Combobox,
                  dict(textvariable=self.norm_mode_var, values=NORM_MODE_CHOICES,
                       state="readonly", width=22))

        # sod_v1: iw3s Salient-Object-Detection legt die Nullparallax-Ebene pro
        # Frame aufs Hauptmotiv; der Konvergenz-Slider steuert dann die Position
        # innerhalb des Motivs statt eine feste Tiefe.
        self.convergence_mode_var = tk.StringVar(value="sod_v1")
        self.convergence_mode_var.trace_add(
            "write", lambda *_: (self._on_convergence_mode_change(), self._update_command()))
        self._row(stereo, 6, "Konvergenz-Modus:", ttk.Combobox,
                  dict(textvariable=self.convergence_mode_var,
                       values=CONVERGENCE_MODE_CHOICES, state="readonly", width=22))

        self.convergence_ema_var = tk.DoubleVar(value=0.9)
        self.convergence_ema_var.trace_add("write", lambda *_: self._update_command())
        self.convergence_ema_spin = self._row(
            stereo, 7, "Konvergenz-EMA:", ttk.Spinbox,
            dict(textvariable=self.convergence_ema_var, from_=0.0, to=0.99,
                 increment=0.05, width=6))

        self.edge_dilation_var = tk.IntVar(value=2)
        self.edge_dilation_var.trace_add("write", lambda *_: self._update_command())
        self._row(stereo, 8, "Edge Dilation (px):", ttk.Spinbox,
                  dict(textvariable=self.edge_dilation_var, from_=0, to=30,
                       increment=1, width=6))

        self.reflect_pad_frac_var = tk.StringVar(value="0.0625")
        self.reflect_pad_frac_var.trace_add("write", lambda *_: self._update_command())
        self._row(stereo, 9, "Reflect Pad (0=aus):", ttk.Combobox,
                  dict(textvariable=self.reflect_pad_frac_var,
                       values=REFLECT_PAD_CHOICES,
                       state="readonly", width=10))

        self.max_width_var = tk.StringVar(value="")
        self.max_width_var.trace_add("write", lambda *_: self._update_command())
        self._row(stereo, 10, "Max Width (px):", ttk.Entry,
                  dict(textvariable=self.max_width_var, width=8))
        ttk.Label(stereo, text="(leer = keine Begrenzung)", foreground="gray").grid(
            row=10, column=2, sticky="w", padx=4)

        # nunif-Stand für die ML-Methoden: leer = Klon in ~/.cache/nunif_repo (master),
        # sonst eigener Worktree ~/.cache/nunif_repo@<Ref>. monobw* setzt "dev" automatisch.
        self.nunif_ref_var = tk.StringVar(value="")
        self.nunif_ref_var.trace_add("write", lambda *_: self._update_command())
        self._row(stereo, 11, "nunif-Ref:", ttk.Entry,
                  dict(textvariable=self.nunif_ref_var, width=8))
        ttk.Label(stereo, text="(leer = master; monobw* → dev)", foreground="gray").grid(
            row=11, column=2, sticky="w", padx=4)

        # ── Hole-Filling (nur ML-Inpaint, rechts über Ausgabe-Format) ──
        self.holes_frame = ttk.LabelFrame(right_col, text="Hole-Filling (ML-Inpaint)")
        self.holes_frame.grid(row=0, column=0, sticky="ew")
        self.holes_frame.columnconfigure(1, weight=1)

        self.inner_dilation_var = tk.IntVar(value=0)
        self.inner_dilation_var.trace_add("write", lambda *_: self._update_command())
        self._row(self.holes_frame, 0, "Inner Dilation (px):", ttk.Spinbox,
                  dict(textvariable=self.inner_dilation_var, from_=0, to=30,
                       increment=1, width=6))

        self.outer_dilation_var = tk.IntVar(value=0)
        self.outer_dilation_var.trace_add("write", lambda *_: self._update_command())
        self._row(self.holes_frame, 1, "Outer Dilation (px):", ttk.Spinbox,
                  dict(textvariable=self.outer_dilation_var, from_=0, to=30,
                       increment=1, width=6))

        # Alternative Inpaint-Gewichte aus iw3s inpaint_models.yml (leer = light_inpaint_v1)
        self.inpaint_model_var = tk.StringVar(value="")
        self.inpaint_model_var.trace_add("write", lambda *_: self._update_command())
        self._row(self.holes_frame, 2, "Inpaint-Modell:", ttk.Entry,
                  dict(textvariable=self.inpaint_model_var, width=20))
        ttk.Label(self.holes_frame, text="(leer = light_inpaint_v1)",
                  foreground="gray").grid(row=2, column=2, sticky="w", padx=4)

        # Kontext-Frames vor/nach jedem 12-Frame-Inpaint-Block (symmetrisch; 5 ist das
        # Maximum, weil pro Block 12 - 2·N ≥ 1 neue Frames übrig bleiben müssen).
        # Asymmetrische Werte "VOR NACH" gibt es nur auf der Kommandozeile.
        self.overlap_var = tk.StringVar(value=str(OVERLAP_DEFAULT))
        self.overlap_var.trace_add("write", lambda *_: self._update_command())
        self._row(self.holes_frame, 3, "Overlap-Frames:", ttk.Combobox,
                  dict(textvariable=self.overlap_var, values=OVERLAP_CHOICES,
                       state="readonly", width=4))
        ttk.Label(self.holes_frame, text="(Standard 3; mehr = ruhiger, aber langsamer)",
                  foreground="gray").grid(row=3, column=2, sticky="w", padx=4)

        # ── Ausgabe-Format (rechts unter Hole-Filling) ──
        fmt_frame = ttk.LabelFrame(right_col, text="Ausgabe-Format")
        fmt_frame.grid(row=1, column=0, sticky="ew", pady=(8, 0))
        fmt_frame.columnconfigure(1, weight=1)

        self.format_var = tk.StringVar(value="half-sbs")
        self.format_var.trace_add("write", lambda *_: (self._on_format_change(),
                                                        self._update_command()))
        self._row(fmt_frame, 0, "Format:", ttk.Combobox,
                  dict(textvariable=self.format_var, values=FORMAT_CHOICES,
                       state="readonly", width=22))

        self.anaglyph_var = tk.StringVar(value="dubois")
        self.anaglyph_var.trace_add("write", lambda *_: self._update_command())
        ttk.Label(fmt_frame, text="Anaglyphen-Methode:").grid(
            row=1, column=0, sticky="w", **pad)
        self.anaglyph_combo = ttk.Combobox(fmt_frame, textvariable=self.anaglyph_var,
                                           values=ANAGLYPH_CHOICES, state="readonly", width=22)
        self.anaglyph_combo.grid(row=1, column=1, sticky="w", **pad)

        # ── Floating Window (rechts unter Ausgabe-Format) ──
        fw_frame = ttk.LabelFrame(right_col, text="Floating Window")
        fw_frame.grid(row=2, column=0, sticky="ew", pady=(8, 0))
        fw_frame.columnconfigure(1, weight=1)

        self.floating_window_var = tk.BooleanVar(value=False)
        self.floating_window_var.trace_add(
            "write", lambda *_: (self._on_floating_window_change(), self._update_command()))
        ttk.Checkbutton(fw_frame, text="Floating Window in Ausgabe einbrennen",
                        variable=self.floating_window_var).grid(
            row=0, column=0, columnspan=2, sticky="w", padx=8, pady=4)

        self.fw_smoothing_var = tk.IntVar(value=12)
        self.fw_smoothing_var.trace_add("write", lambda *_: self._update_command())
        self.fw_smoothing_spin = self._row(
            fw_frame, 1, "FW-Glättung (Frames):", ttk.Spinbox,
            dict(textvariable=self.fw_smoothing_var, from_=1, to=120, width=20))

        # Deckelung der Balkenbreite: begrenzt, wie breit ein Balken werden darf,
        # damit ein Ausreißer in der Tiefenkarte nicht das halbe Bild schwarz zieht.
        # Wer weiß, dass sein Material die Balken braucht, hebt sie an oder ab.
        self.max_bar_var = tk.DoubleVar(value=DEFAULT_MAX_BAR_PCT)
        self.max_bar_var.trace_add("write", lambda *_: self._update_command())
        self.max_bar_spin = self._row(
            fw_frame, 2, "Max. Balkenbreite (%):", ttk.Spinbox,
            dict(textvariable=self.max_bar_var, from_=MAX_BAR_PCT_MIN,
                 to=MAX_BAR_PCT_MAX, increment=0.5, width=20))

        self.max_bar_off_var = tk.BooleanVar(value=False)
        self.max_bar_off_var.trace_add(
            "write", lambda *_: (self._on_floating_window_change(), self._update_command()))
        self.max_bar_off_check = ttk.Checkbutton(
            fw_frame, text="Deckelung ganz abschalten (Balken folgt der Tiefenkarte ungebremst)",
            variable=self.max_bar_off_var)
        self.max_bar_off_check.grid(row=3, column=0, columnspan=2, sticky="w", padx=8, pady=4)

        # ── Befehlsvorschau (volle Breite) ──
        cmd_frame = ttk.LabelFrame(self, text="Befehl")
        cmd_frame.grid(row=2, column=0, columnspan=2, sticky="ew", **pad)
        cmd_frame.columnconfigure(0, weight=1)
        self.cmd_text = tk.Text(cmd_frame, height=3, wrap="word", state="disabled",
                                font=("Menlo", 11), background="#f0f0f0",
                                foreground="#1a1a1a")
        self.cmd_text.grid(row=0, column=0, sticky="ew", padx=6, pady=4)

        # ── Buttons (volle Breite) ──
        btn_frame = ttk.Frame(self)
        btn_frame.grid(row=3, column=0, columnspan=2, sticky="e", **pad)
        self.run_btn = ttk.Button(btn_frame, text="▶  Ausführen", command=self._run)
        self.run_btn.pack(side="right", padx=4)
        self.cancel_btn = ttk.Button(btn_frame, text="■  Abbrechen", command=self._cancel,
                                     state="disabled")
        self.cancel_btn.pack(side="right", padx=4)

        # ── Fortschritt (volle Breite) ──
        prog_frame = ttk.LabelFrame(self, text="Fortschritt")
        prog_frame.grid(row=4, column=0, columnspan=2, sticky="ew", **pad)
        prog_frame.columnconfigure(0, weight=1)

        self.progress_var = tk.DoubleVar(value=0.0)
        self.progress_bar = ttk.Progressbar(prog_frame, mode="determinate",
                                            maximum=100.0, variable=self.progress_var)
        self.progress_bar.grid(row=0, column=0, sticky="ew", padx=8, pady=(6, 2))

        self.progress_text_var = tk.StringVar(value="Bereit.")
        ttk.Label(prog_frame, textvariable=self.progress_text_var).grid(
            row=1, column=0, sticky="w", padx=8, pady=(0, 6))

        # ── Ausgabe-Log (volle Breite) ──
        out_frame = ttk.LabelFrame(self, text="Ausgabe")
        out_frame.grid(row=5, column=0, columnspan=2, sticky="nsew", **pad)
        out_frame.columnconfigure(0, weight=1)
        out_frame.rowconfigure(0, weight=1)
        self.rowconfigure(5, weight=1)

        self.output_text = tk.Text(out_frame, height=14, wrap="word",
                                   font=("Menlo", 11), state="disabled")
        scrollbar = ttk.Scrollbar(out_frame, command=self.output_text.yview)
        self.output_text.configure(yscrollcommand=scrollbar.set)
        self.output_text.grid(row=0, column=0, sticky="nsew", padx=(6, 0), pady=4)
        scrollbar.grid(row=0, column=1, sticky="ns", pady=4, padx=(0, 4))

    def _poll_signals(self):
        """Hält die Ereignisschleife wach, damit Python Signale zeitnah zustellt."""
        self.after(300, self._poll_signals)

    # ── Einstellungen merken ─────────────────────────────────────────────────

    def _load_settings(self):
        """Parameter der letzten Sitzung übernehmen; Unbrauchbares bleibt auf Standard."""
        try:
            data = json.loads(SETTINGS_FILE.read_text(encoding="utf-8"))
        except (OSError, ValueError):       # noch keine Datei oder beschädigt
            return
        if not isinstance(data, dict):
            return
        for name, allowed in SETTINGS.items():
            if name in data and _setting_valid(data[name], allowed):
                getattr(self, name).set(data[name])

    def _save_settings(self):
        data = {}
        for name in SETTINGS:
            try:
                data[name] = getattr(self, name).get()
            except tk.TclError:
                pass                        # leeres Zahlenfeld → nächstes Mal Standard
        try:
            SETTINGS_FILE.parent.mkdir(parents=True, exist_ok=True)
            # Erst daneben schreiben, dann ersetzen: ein Abbruch lässt die alte Datei heil.
            tmp = SETTINGS_FILE.with_suffix(".tmp")
            tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
            tmp.replace(SETTINGS_FILE)
        except OSError as e:
            print(f"Einstellungen nicht gespeichert: {e}", file=sys.stderr)

    # ── Hilfsmethoden ────────────────────────────────────────────────────────

    def _row(self, parent, row, label, widget_cls, widget_kwargs):
        ttk.Label(parent, text=label).grid(row=row, column=0, sticky="w", padx=8, pady=4)
        w = widget_cls(parent, **widget_kwargs)
        w.grid(row=row, column=1, sticky="w", padx=8, pady=4)
        return w

    def _slider_row(self, parent, row, label, var, from_, to, resolution):
        ttk.Label(parent, text=label).grid(row=row, column=0, sticky="w", padx=8, pady=4)
        frame = ttk.Frame(parent)
        frame.grid(row=row, column=1, sticky="w", padx=8, pady=4)
        slider = ttk.Scale(frame, variable=var, from_=from_, to=to, length=180,
                           command=lambda v: var.set(round(float(v) / resolution) * resolution))
        slider.pack(side="left")
        ttk.Label(frame, textvariable=var, width=5).pack(side="left", padx=6)

    def _on_mode_change(self):
        if self.batch_mode.get():
            self.input_label.configure(text="Verzeichnis:")
            self.depth_var.set("")
            self.depth_entry.configure(state="disabled")
            self.depth_browse_btn.configure(state="disabled")
        else:
            self.input_label.configure(text="Videodatei:")
            self.depth_entry.configure(state="normal")
            self.depth_browse_btn.configure(state="normal")
        self.input_var.set("")
        self._update_command()

    def _browse(self):
        if self.batch_mode.get():
            path = filedialog.askdirectory(title="Verzeichnis mit Videos wählen")
        else:
            path = filedialog.askopenfilename(
                title="Videodatei wählen",
                filetypes=[("Videodateien", "*.mp4 *.mov *.mkv"), ("Alle Dateien", "*")]
            )
        if path:
            self.input_var.set(path)

    def _browse_depth(self):
        path = filedialog.askopenfilename(
            title="Tiefendatei wählen",
            filetypes=[("Tiefendaten", "*.npz *.mp4"), ("Alle Dateien", "*")]
        )
        if path:
            self.depth_var.set(path)

    def _on_format_change(self):
        state = "readonly" if self.format_var.get() == "anaglyph" else "disabled"
        self.anaglyph_combo.configure(state=state)

    def _on_inpainting_change(self):
        is_ml_inpaint = self.inpainting_var.get() in ML_INPAINT_METHODS
        for child in self.holes_frame.winfo_children():
            # Comboboxen zurück auf readonly, sonst wären sie nach dem Aktivieren editierbar
            enabled = "readonly" if isinstance(child, ttk.Combobox) else "normal"
            try:
                child.configure(state=enabled if is_ml_inpaint else "disabled")
            except tk.TclError:
                pass

    def _on_convergence_mode_change(self):
        # Die EMA-Glättung greift nur bei der automatischen Konvergenz.
        state = "normal" if self.convergence_mode_var.get() == "sod_v1" else "disabled"
        self.convergence_ema_spin.configure(state=state)

    def _on_floating_window_change(self):
        state = "normal" if self.floating_window_var.get() else "disabled"
        self.fw_smoothing_spin.configure(state=state)
        self.max_bar_off_check.configure(state=state)
        # Bei abgeschalteter Deckelung ist der Prozentwert bedeutungslos — das Feld
        # bleibt sichtbar, aber gesperrt, damit klar ist, dass es gerade nichts tut.
        self.max_bar_spin.configure(
            state="normal" if state == "normal" and not self.max_bar_off_var.get()
            else "disabled")

    def _build_command(self):
        target = self.input_var.get().strip()
        if not target:
            return []

        cmd = [str(SCRIPT), target]
        if not self.batch_mode.get():
            depth = self.depth_var.get().strip()
            if depth:
                cmd += ["--depth", depth]
        cmd += ["--inpainting", self.inpainting_var.get()]
        cmd += ["--format", self.format_var.get()]
        if self.format_var.get() == "anaglyph":
            cmd += ["--anaglyph-method", self.anaglyph_var.get()]
        cmd += ["--synthetic-view", self.synthetic_var.get()]
        cmd += ["--divergence", f"{self.divergence_var.get():.2f}"]
        cmd += ["--convergence", f"{self.convergence_var.get():.2f}"]
        if self.convergence_mode_var.get() != "constant":
            cmd += ["--convergence-mode", self.convergence_mode_var.get()]
            cmd += ["--convergence-ema-decay", f"{self.convergence_ema_var.get():.2f}"]
        cmd += ["--depth-near", self.depth_near_var.get()]
        cmd += ["--norm-mode", self.norm_mode_var.get()]
        cmd += ["--edge-dilation", str(self.edge_dilation_var.get())]
        _rp_frac = float(self.reflect_pad_frac_var.get())
        if _rp_frac > 0:
            cmd += ["--reflect-pad"]
            cmd += ["--reflect-pad-frac", str(_rp_frac)]
        if self.max_width_var.get().strip():
            cmd += ["--max-width", self.max_width_var.get().strip()]
        nunif_ref = self.nunif_ref_var.get().strip()
        if not nunif_ref and self.inpainting_var.get() in NUNIF_DEV_METHODS:
            nunif_ref = "dev"
        if nunif_ref:
            cmd += ["--nunif-ref", nunif_ref]
        if self.inpainting_var.get() in ML_INPAINT_METHODS:
            cmd += ["--inner-dilation", str(self.inner_dilation_var.get())]
            cmd += ["--outer-dilation", str(self.outer_dilation_var.get())]
            if self.inpaint_model_var.get().strip():
                cmd += ["--inpaint-model", self.inpaint_model_var.get().strip()]
            if self.overlap_var.get() != str(OVERLAP_DEFAULT):
                cmd += ["--inpaint-overlap-frames", self.overlap_var.get()]
        if self.floating_window_var.get():
            cmd += ["--floating-window", "--fw-smoothing", str(self.fw_smoothing_var.get())]
            pct = (MAX_BAR_PCT_MAX if self.max_bar_off_var.get()
                   else float(self.max_bar_var.get()))
            cmd += ["--max-bar-pct", f"{pct:g}"]
        return cmd

    def _update_command(self):
        # Beim Tippen ist ein Spinbox-Feld zwischendurch leer; IntVar/DoubleVar.get()
        # wirft dann TclError. In der Vorschau ist das normal, kein Fehler.
        try:
            cmd, hint = self._build_command(), ""
        except tk.TclError:
            cmd, hint = [], f"({INVALID_NUMBER_HINT})"
        self.cmd_text.configure(state="normal")
        self.cmd_text.delete("1.0", "end")
        self.cmd_text.insert("end", hint)
        if cmd:
            self.cmd_text.insert("end", " ".join(
                f'"{c}"' if " " in c else c for c in cmd
            ))
        self.cmd_text.configure(state="disabled")

    def _append_output(self, text):
        self.output_text.configure(state="normal")
        self.output_text.insert("end", text)
        self.output_text.see("end")
        self.output_text.configure(state="disabled")

    def _probe_batch(self, directory):
        """Frameanzahlen aller Batch-Videos ermitteln (Hintergrund-Thread)."""
        try:
            mapping = {}
            for p in _batch_video_files(directory):
                if self.proc is None and mapping:
                    return          # Lauf schon beendet/abgebrochen
                n = _probe_frame_count(p)
                if n:
                    mapping[p.name] = n
            if mapping:
                self.after(0, self._set_frame_map, mapping)
        except OSError:
            pass                    # Restzeit faellt auf die Ersatzschaetzung zurueck

    def _handle_line(self, line):
        """Eine Ausgabezeile: Fortschritt auswerten, Rest ins Log."""
        if not self._parse_progress(line):
            self._append_output(line)

    # ── Fortschritt ──────────────────────────────────────────────────────────

    def _reset_progress(self):
        now = time.monotonic()
        self._prog_t0 = now
        self._prog_files_total = None   # im Batch erst mit der Kopfzeile bekannt
        self._prog_file_idx = 1
        self._prog_file_name = ""
        self._prog_frame = (0, 0)
        self._prog_frac_in_file = 0.0
        self._prog_file_t0 = now        # Beginn der aktuellen Datei
        self._prog_frames_t0 = None     # Beginn der Frame-Schleife der aktuellen Datei
        self._prog_rate = None          # geglaettete Sekunden pro Frame
        self._prog_file_durations = []  # Wanduhr-Dauer abgeschlossener Dateien
        self._prog_preludes = []        # Vorlauf je Datei (Modell laden, dekodieren)
        self._prog_frame_map = {}       # Dateiname -> Frameanzahl (vorab per ffprobe)
        self._prog_seen_names = []      # bereits begonnene Dateien, in Reihenfolge
        self.progress_var.set(0.0)
        self.progress_text_var.set("Vorbereitung …")

    def _start_file(self, now):
        """Zaehler auf eine neue Batch-Datei umstellen."""
        if self._prog_frac_in_file > 0:
            self._prog_file_durations.append(now - self._prog_file_t0)
        if self._prog_frames_t0 is not None:
            self._prog_preludes.append(self._prog_frames_t0 - self._prog_file_t0)
        self._prog_file_t0 = now
        self._prog_frames_t0 = None
        self._prog_frac_in_file = 0.0
        self._prog_frame = (0, 0)

    def _set_frame_map(self, mapping):
        """Vorab ermittelte Frameanzahlen uebernehmen (aus dem Probe-Thread).

        Die Probe laeuft parallel zum Start des Prozesses, es koennen also schon
        Dateien gemeldet worden sein — die werden ueber _prog_seen_names mitgezaehlt.
        """
        self._prog_frame_map = mapping
        self._update_progress_ui()

    def _parse_progress(self, line):
        """Wertet eine Ausgabezeile aus. True = reine Fortschrittszeile (nicht ins Log)."""
        stripped = line.rstrip("\n")

        now = time.monotonic()

        m = RE_TQDM.match(stripped)
        if m:
            cur, total = int(m.group(1)), int(m.group(2))
            if self._prog_frames_t0 is None:
                # Erste tqdm-Zeile: ab hier laeuft die eigentliche Frame-Schleife.
                # Alles davor (Modell laden, Video dekodieren) darf nicht in die
                # Frame-Rate einfliessen, sonst wird die Restzeit zu gross.
                self._prog_frames_t0 = now
            elif cur > 0:
                rate = (now - self._prog_frames_t0) / cur
                self._prog_rate = (rate if self._prog_rate is None
                                   else 0.7 * self._prog_rate + 0.3 * rate)
            self._prog_frame = (cur, total)
            self._prog_frac_in_file = cur / total if total else 0.0
            self._update_progress_ui()
            return True   # tqdm-Zeilen wuerden das Log sonst zumuellen

        m = RE_BATCH_TOTAL.search(stripped)
        if m:
            self._prog_files_total = int(m.group(1))
            self._update_progress_ui()
            return False

        m = RE_BATCH_FILE.match(stripped)
        if m:
            self._start_file(now)
            self._prog_file_idx = int(m.group(1))
            self._prog_files_total = int(m.group(2))
            self._prog_file_name = m.group(3).strip()
            self._prog_seen_names.append(self._prog_file_name)
            self._update_progress_ui()
            return False

        if RE_FILE_DONE.match(stripped):
            # Die letzte tqdm-Zeile kann vor 100 % stehen — Datei sauber abschliessen.
            self._prog_frac_in_file = 1.0
            self._update_progress_ui()
            return False

        return False

    def _overall_fraction(self):
        """Gesamtfortschritt 0…1 ueber alle Dateien des Laufs.

        Mit bekannten Frameanzahlen nach Frames gewichtet — sonst zeigte der Balken
        nach einer kurzen Datei denselben Wert wie nach einer langen.
        """
        total_frames = sum(self._prog_frame_map.values())
        if total_frames and self._prog_seen_names:
            done = sum(self._prog_frame_map.get(n, 0) for n in self._prog_seen_names[:-1])
            cur, total = self._prog_frame
            # Bei unbekannter Datei (nicht in der Probe) auf den Anteil zurueckfallen.
            cur_frames = cur if total else 0
            if self._prog_frac_in_file >= 1.0:
                cur_frames = self._prog_frame_map.get(self._prog_seen_names[-1], cur)
            return min(1.0, (done + cur_frames) / total_frames)

        total_files = self._prog_files_total or 1
        done_files = max(0, self._prog_file_idx - 1)
        return min(1.0, (done_files + self._prog_frac_in_file) / total_files)

    def _update_progress_ui(self):
        frac = self._overall_fraction()
        self.progress_var.set(frac * 100.0)

        parts = []
        if self._prog_files_total and self._prog_files_total > 1:
            parts.append(f"Datei {self._prog_file_idx}/{self._prog_files_total}")
            if self._prog_file_name:
                parts.append(self._prog_file_name)
        cur, total = self._prog_frame
        if total:
            parts.append(f"Frame {cur}/{total}")
        parts.append(f"{frac * 100:.0f} %")

        remaining = self._estimate_remaining()
        parts.append(f"noch ca. {_format_duration(remaining)}" if remaining is not None
                     else "Restzeit wird geschätzt …")

        self.progress_text_var.set("  ·  ".join(parts))

    def _estimate_remaining(self):
        """Restzeit in Sekunden, oder None solange die Datenlage zu duenn ist.

        Rest der laufenden Datei aus der gemessenen Frame-Rate; noch nicht
        begonnene Dateien aus der mittleren Dauer der bereits fertigen (und
        ersatzweise aus der Hochrechnung der laufenden).
        """
        now = time.monotonic()
        cur, total = self._prog_frame
        if self._prog_rate is None:
            return None
        if not total:
            # Zwischen zwei Batch-Dateien: die Frameanzahl der neuen ist noch nicht
            # gemeldet. Mit der Probe ist sie trotzdem bekannt — sonst gaebe es hier
            # bei jedem Dateiwechsel eine Luecke in der Anzeige.
            total = self._prog_frame_map.get(self._prog_file_name, 0)
            if not total:
                return None

        remaining = (total - cur) * self._prog_rate

        files_total = self._prog_files_total or 1
        files_left = files_total - self._prog_file_idx
        if files_left <= 0:
            return remaining

        prelude = (self._prog_frames_t0 or now) - self._prog_file_t0
        avg_prelude = (sum(self._prog_preludes) / len(self._prog_preludes)
                       if self._prog_preludes else prelude)

        # Frames der noch gar nicht begonnenen Dateien = alle minus die bereits
        # gemeldeten (die laufende eingeschlossen, deren Rest oben schon zaehlt).
        seen = sum(self._prog_frame_map.get(n, 0) for n in self._prog_seen_names)
        unseen_frames = sum(self._prog_frame_map.values()) - seen
        if self._prog_frame_map and unseen_frames > 0:
            # Frameanzahlen der noch offenen Dateien sind bekannt (ffprobe vorab) —
            # damit stimmt die Restzeit auch bei stark unterschiedlich langen Clips.
            remaining += unseen_frames * self._prog_rate + files_left * avg_prelude
        else:
            # Ersatzweise: mittlere Dauer der fertigen Dateien, sonst die laufende
            # aus ihren Bestandteilen. Nicht (Dauer/Fortschritt) — das wuerde den
            # einmaligen Vorlauf mit hochskalieren.
            avg = (sum(self._prog_file_durations) / len(self._prog_file_durations)
                   if self._prog_file_durations else prelude + total * self._prog_rate)
            remaining += files_left * avg

        return remaining

    def _finish_progress(self, ok):
        if ok:
            self.progress_var.set(100.0)
            elapsed = time.monotonic() - self._prog_t0
            self.progress_text_var.set(f"Fertig in {_format_duration(elapsed)}.")
        else:
            self.progress_text_var.set(
                f"Abgebrochen bei {self._overall_fraction() * 100:.0f} %."
            )

    def _run(self):
        try:
            cmd = self._build_command()
        except tk.TclError:
            self._append_output(f"❌ {INVALID_NUMBER_HINT}.\n")
            return
        if not cmd:
            label = "Verzeichnis" if self.batch_mode.get() else "Videodatei"
            self._append_output(f"❌ Kein {label} ausgewählt.\n")
            return

        self._save_settings()
        self._cancelled = False
        self.run_btn.configure(state="disabled")
        self.output_text.configure(state="normal")
        self.output_text.delete("1.0", "end")
        self.output_text.configure(state="disabled")
        self._reset_progress()
        mode_label = "Batch" if self.batch_mode.get() else "Einzeldatei"
        self._append_output(f"▶ {mode_label}: {Path(cmd[1]).name} …\n\n")

        if self.batch_mode.get():
            # Frameanzahlen der Batch-Dateien nebenher ermitteln. Ohne sie muesste die
            # Restzeit annehmen, alle Dateien seien gleich lang — bei gemischten
            # Laengen liegt sie damit anfangs weit daneben. Laeuft nebenlaeufig, der
            # Prozess startet sofort; bis die Werte da sind greift der Ersatzpfad.
            threading.Thread(target=self._probe_batch, args=(Path(cmd[1]),),
                             daemon=True).start()

        def _worker():
            try:
                # Eigene Prozessgruppe (start_new_session), damit der Abbrechen-Button
                # den ganzen Baum (Shell + conda-Python + ffmpeg) beenden kann.
                proc = subprocess.Popen(
                    cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                    text=True, bufsize=1, start_new_session=True
                )
                self.proc = proc
                self.after(0, self.cancel_btn.configure, {"state": "normal"})
                for line in proc.stdout:
                    # Auswertung im GUI-Thread, damit Fortschrittszustand und
                    # Widgets nicht aus zwei Threads angefasst werden.
                    self.after(0, self._handle_line, line)
                proc.wait()
                ok = not self._cancelled and proc.returncode == 0
                if self._cancelled:
                    status = "⏹ Abgebrochen."
                else:
                    status = "✅ Fertig." if proc.returncode == 0 else f"❌ Fehler (Code {proc.returncode})."
                self.after(0, self._append_output, f"\n{status}\n")
                self.after(0, self._finish_progress, ok)
            except Exception as e:
                self.after(0, self._append_output, f"\n❌ {e}\n")
            finally:
                self.proc = None
                self.after(0, self.run_btn.configure, {"state": "normal"})
                self.after(0, self.cancel_btn.configure, {"state": "disabled"})

        threading.Thread(target=_worker, daemon=True).start()

    def _cancel(self):
        proc = self.proc
        if proc is None or proc.poll() is not None:
            return
        self._cancelled = True
        self.cancel_btn.configure(state="disabled")
        self._append_output("\n⏹ Abbruch angefordert – beende Prozesse …\n")
        # Beenden im Thread, damit die UI nicht blockiert (SIGKILL-Eskalation wartet kurz).
        threading.Thread(target=_terminate_process_tree, args=(proc,), daemon=True).start()

    def _on_close(self):
        self._save_settings()
        proc = self.proc
        if proc is not None and proc.poll() is None:
            self._cancelled = True
            try:
                os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
            except (AttributeError, ProcessLookupError, OSError):
                try:
                    proc.terminate()
                except OSError:
                    pass
        self.destroy()


if __name__ == "__main__":
    app = Depth2StereoGUI()
    app.mainloop()
