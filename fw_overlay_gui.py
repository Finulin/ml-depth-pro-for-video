#!/usr/bin/env python3
"""Tkinter-GUI für fw-overlay — transparente Floating-Window-Videos aus echtem Stereo.

Baut die Kommandozeile für das fw-overlay-Binary und führt es aus. Zusätzlich
eine Live-Vorschau: über den Frame-Slider wird ein Einzelbild geholt, der Balken
mit derselben Rechnung wie im Renderlauf eingezeichnet und die gemessene
Disparität angezeigt — damit lässt sich d0 einstellen, ohne den Clip jedes Mal
komplett durchzurendern.
"""

import os
import shutil
import subprocess
import sys
import threading
import time
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, ttk

from gui_settings import SETTINGS_DIR, bind_quit, load_settings, save_settings

FORMAT_CHOICES = ["lr", "half-sbs", "full-sbs", "top-bottom"]
PREVIEW_MAX_W = 640          # Anzeigebreite der Vorschau in Pixeln
PREVIEW_MAX_H = 400          # Anzeigehöhe — begrenzt auch Hochformat-Clips
PREVIEW_DEBOUNCE_MS = 150    # Ruhezeit, bevor ein Slider-Wert eine Vorschau auslöst

# Deckelung der Balkenbreite in Prozent der Bildbreite. Werte gespiegelt aus
# floating_window.py — die GUI muss ohne die Vorschau-Importe auskommen können,
# unten werden sie durch die echten Konstanten ersetzt, sobald der Import steht.
_DEFAULT_MAX_BAR_PCT = 7.0
MAX_BAR_PCT_MIN = 0.5
MAX_BAR_PCT_MAX = 30.0

# Die Vorschau rechnet selbst und braucht dafür das Paket samt cv2 und PIL.
# Fehlt etwas (GUI außerhalb der Conda-Env gestartet), bleibt der Rest der GUI
# benutzbar und nur die Vorschau meldet sich ab.
sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))
try:
    import cv2
    from depth_pro.cli.floating_window import (
        _DFW_MAX_FRAC,
        _DFW_MAX_FRAC_MAX,
        _DFW_MAX_FRAC_MIN,
        find_depth_file,
        find_lr_files,
        max_frac_from_pct,
    )
    from depth_pro.cli.fw_overlay import (
        DispScale,
        FwWidthTracker,
        base_name_from_left,
        find_disp_sidecar,
    )
    from depth_pro.cli.videoio import (
        DepthSource,
        probe_dimensions,
        probe_fps,
        probe_frame_count,
        rgb_frame_stream,
    )
    from PIL import Image, ImageTk

    # round(): 0.07 * 100 ergibt 7.000000000000001 und stünde so in der Spinbox.
    _DEFAULT_MAX_BAR_PCT = round(_DFW_MAX_FRAC * 100, 3)
    MAX_BAR_PCT_MIN = round(_DFW_MAX_FRAC_MIN * 100, 3)
    MAX_BAR_PCT_MAX = round(_DFW_MAX_FRAC_MAX * 100, 3)

    PREVIEW_IMPORT_ERROR = None
except ImportError as exc:                                  # pragma: no cover
    PREVIEW_IMPORT_ERROR = exc

# Zuletzt eingestellte Parameter (ohne Clip, Ausgabe-Prefix und Frame); löschen = Standardwerte
SETTINGS_FILE = SETTINGS_DIR / "fw_overlay_gui.json"
# Gespeicherte Parameter: Attributname -> erlaubte Werte (siehe gui_settings.py)
SETTINGS = {
    "d0_var": (-200.0, 500.0),
    "max_bar_var": (MAX_BAR_PCT_MIN, MAX_BAR_PCT_MAX),
    "max_bar_off_var": bool,
    "smoothing_var": (1, 120),
    "format_var": FORMAT_CHOICES,
    "eye_var": ["L", "R"],
}


def _find_binary() -> str:
    """Sucht das fw-overlay-Binary ohne Conda-Aktivierung."""
    candidate = Path(sys.executable).parent / "fw-overlay"
    if candidate.exists():
        return str(candidate)
    known = Path("/opt/anaconda3/envs/depth-pro-for-video/bin/fw-overlay")
    if known.exists():
        return str(known)
    return shutil.which("fw-overlay") or "fw-overlay"


BINARY = _find_binary()

#: Verhindert eine Neustart-Schleife, falls auch der Env-Interpreter nichts findet.
_REEXEC_FLAG = "FW_OVERLAY_GUI_REEXEC"


def _env_python():
    """Interpreter der Env, in der das fw-overlay-Binary liegt (oder None)."""
    binary = Path(BINARY)
    if not binary.is_absolute():
        return None
    for name in ("python3", "python"):
        candidate = binary.parent / name
        if candidate.exists():
            return candidate
    return None


def _reexec_in_env():
    """Fehlen die Vorschau-Module, unter dem Env-Interpreter neu starten.

    'python fw_overlay_gui.py' erwischt sonst leicht die Anaconda-Basis-Env,
    in der cv2/PIL nicht liegen — die Vorschau meldete sich dann ab, obwohl
    alles installiert ist. Der Interpreter neben dem gefundenen fw-overlay-
    Binary ist per Definition der passende; dieselbe Suche wie _find_binary().
    """
    if PREVIEW_IMPORT_ERROR is None or os.environ.get(_REEXEC_FLAG):
        return
    python = _env_python()
    if python is None or python.resolve() == Path(sys.executable).resolve():
        return
    # flush: in eine Pipe (IDE, Logdatei) wird stdout sonst blockweise gepuffert
    # und execv wirft den Puffer weg — die Meldung ginge genau dann verloren,
    # wenn man sie am ehesten braucht.
    print(f"⚠️  {PREVIEW_IMPORT_ERROR} in {sys.executable}", flush=True)
    print(f"↻  Starte neu mit {python}", flush=True)
    os.environ[_REEXEC_FLAG] = "1"
    os.execv(str(python), [str(python), str(Path(__file__).resolve()), *sys.argv[1:]])


def _format_eta(seconds):
    """Restzeit kompakt und lesbar: '2 h 05 min', '3 min 20 s', '45 s'."""
    seconds = max(0, int(round(seconds)))
    if seconds >= 3600:
        return f"{seconds // 3600} h {(seconds % 3600) // 60:02d} min"
    if seconds >= 60:
        return f"{seconds // 60} min {seconds % 60:02d} s"
    return f"{seconds} s"


class Clip:
    """Aufgelöste Eingaben eines Clips plus alles, was die Vorschau davon braucht."""

    def __init__(self, left: Path):
        """Rechtes Auge, Tiefe und Skala neben dem linken Auge aufsuchen."""
        self.left = left
        self.base = base_name_from_left(left)
        _, self.right = find_lr_files(left.parent, self.base)
        self.depth = find_depth_file(left.parent, self.base)
        self.scale_path = find_disp_sidecar(self.depth) if self.depth else None

        self.scale = None
        self.scale_error = None
        if self.scale_path:
            try:
                self.scale = DispScale.load(self.scale_path)
            except (ValueError, OSError, KeyError) as exc:
                self.scale_error = str(exc)

        self.width, self.height = probe_dimensions(str(left))
        self.fps = probe_fps(str(left))
        counts = [n for n in (probe_frame_count(str(left)),
                              probe_frame_count(str(self.right)) if self.right else 0) if n]
        self.n_frames = min(counts) if counts else 0

    @property
    def ready(self):
        """True, wenn alle vier Bausteine da sind."""
        return bool(self.right and self.depth and self.scale)


class PreviewWorker:
    """Rechnet ein Vorschaubild in einem Hintergrund-Thread.

    Für die geglättete Balkenbreite werden 3 x Glättung Tiefenframes VOR dem
    Zielframe mitdekodiert und der Glätter damit vorgeladen — sonst zeigte die
    Vorschau nur den ungeglätteten Sprung. Da per '-ss' gesprungen wird, ist der
    Vorlauf eine gute Näherung, kein exaktes Nachspielen des ganzen Clips.
    """

    def __init__(self, clip: Clip, frame_idx, convergence_px, smoothing, eye, max_bar_pct):
        """Auftrag festhalten; gerechnet wird erst in run().

        max_bar_pct wird hier schon geprüft, damit ein unsinniger Wert im
        Spinbox-Feld die Vorschau überspringt statt sie fehlschlagen zu lassen.
        """
        self.clip = clip
        self.frame_idx = frame_idx
        self.convergence_px = convergence_px
        self.smoothing = max(1, smoothing)
        self.eye = eye
        self.max_bar_pct = max_bar_pct
        self.max_frac = max_frac_from_pct(max_bar_pct)

    def run(self):
        """(BGR-Bild mit Balken, Statuszeile) — oder (None, Fehlertext)."""
        clip = self.clip
        W, H = clip.width, clip.height
        lead = min(self.frame_idx, 3 * self.smoothing)
        start = self.frame_idx - lead

        depth_source = DepthSource(clip.depth)
        tracker = FwWidthTracker(clip.scale, self.convergence_px, self.smoothing,
                                 self.max_frac)
        fw_l = fw_r = 0
        seen = 0
        stream = depth_source.frames(start=start, count=lead + 1)
        try:
            for depth in stream:
                fw_l, fw_r = tracker.feed(depth, W, H)
                seen += 1
        finally:
            stream.close()
        if seen == 0:
            return None, f"Kein Tiefenframe bei Index {self.frame_idx}."

        source = clip.left if self.eye == "L" else clip.right
        frames = rgb_frame_stream(str(source), W, H, start_frame=self.frame_idx,
                                  count=1, fps=clip.fps)
        try:
            image = next(iter(frames), None)
        finally:
            frames.close()
        if image is None:
            return None, f"Kein Bild bei Frame {self.frame_idx}."

        image = image.copy()
        # Balken wie im Renderlauf: linke Kante ins linke Auge, rechte ins rechte.
        if self.eye == "L" and fw_l > 0:
            image[:, :fw_l] = 0
        elif self.eye == "R" and fw_r > 0:
            image[:, W - fw_r:] = 0

        # In den Anzeigerahmen einpassen — auch die Höhe, sonst sprengt ein
        # Hochformat-Clip das Fenster.
        fit = min(PREVIEW_MAX_W / W, PREVIEW_MAX_H / H, 1.0)
        if fit < 1.0:
            image = cv2.resize(image, (max(1, round(W * fit)), max(1, round(H * fit))),
                               interpolation=cv2.INTER_AREA)

        return image, self._status(tracker, fw_l, fw_r, W)

    def _status(self, tracker, fw_l, fw_r, W):
        viol_l, viol_r = tracker.last_violation
        raw_l, raw_r = tracker.last_raw
        cap = tracker.max_bar_px(W)
        text = (f"Randparallaxe (p95): links {viol_l:.1f} px, rechts {viol_r:.1f} px   |   "
                f"Balken roh {raw_l}/{raw_r} px → geglättet {fw_l}/{fw_r} px")
        if max(viol_l, viol_r) > cap:
            text += (f"   ⚠ Deckelung greift ({cap} px = {self.max_bar_pct:g} % "
                     f"der Breite)")
        return text


class FwOverlayGUI(tk.Tk):
    """Hauptfenster."""

    def __init__(self):
        """Fenster aufbauen und in den leeren Ausgangszustand versetzen."""
        super().__init__()
        self.title("Floating Window — transparentes Overlay")
        # In beide Richtungen veränderbar: eine feste Breite hätte keinen Ausweg,
        # falls das Layout auf einem anderen Schirm doch zu breit gerät.
        self.resizable(True, True)
        self._clip = None
        self._preview_job = None
        self._preview_seq = 0
        self._preview_photo = None
        self._reset_progress()
        self._build_ui()
        load_settings(self, SETTINGS_FILE, SETTINGS)
        bind_quit(self, self._on_close)
        self._update_command()
        self._update_max_bar_hint()

    # ── UI aufbauen ──────────────────────────────────────────────────────────

    def _build_ui(self):
        pad = {"padx": 8, "pady": 4}
        # Zwei Spalten: Bedienung links, Vorschau rechts. Einspaltig wäre das
        # Fenster mit einer 640-px-Vorschau über 1100 px hoch und passte auf
        # 1080er Schirme nicht mehr.
        left_col = ttk.Frame(self)
        left_col.grid(row=0, column=0, sticky="nsew")
        left_col.columnconfigure(0, weight=1)
        self.columnconfigure(0, weight=1)
        self.rowconfigure(0, weight=1)

        # ── Eingabe ──
        input_frame = ttk.LabelFrame(left_col, text="Eingabe")
        input_frame.grid(row=0, column=0, sticky="ew", **pad)
        input_frame.columnconfigure(1, weight=1)

        ttk.Label(input_frame, text="Linkes Auge:").grid(row=0, column=0, sticky="w", **pad)
        self.left_var = tk.StringVar()
        self.left_var.trace_add("write", lambda *_: self._on_left_change())
        ttk.Entry(input_frame, textvariable=self.left_var, width=52).grid(
            row=0, column=1, sticky="ew", **pad)
        ttk.Button(input_frame, text="…", width=3,
                   command=self._browse_left).grid(row=0, column=2, **pad)

        self.right_label = self._status_row(input_frame, 1, "Rechtes Auge:")
        self.depth_label = self._status_row(input_frame, 2, "Tiefenkarte:")
        self.scale_label = self._status_row(input_frame, 3, "Disparitäts-Skala:")

        # ── Floating Window ──
        fw_frame = ttk.LabelFrame(left_col, text="Floating Window")
        fw_frame.grid(row=1, column=0, sticky="ew", **pad)
        fw_frame.columnconfigure(1, weight=1)

        ttk.Label(fw_frame, text="Nullparallax d0 (px):").grid(
            row=0, column=0, sticky="w", **pad)
        d0_inner = ttk.Frame(fw_frame)
        d0_inner.grid(row=0, column=1, columnspan=2, sticky="w", **pad)
        self.d0_var = tk.DoubleVar(value=0.0)
        self.d0_var.trace_add("write", lambda *_: (self._update_command(),
                                                   self._schedule_preview()))
        self.d0_scale = ttk.Scale(d0_inner, variable=self.d0_var, from_=0.0, to=100.0,
                                  length=240,
                                  command=lambda v: self.d0_var.set(round(float(v), 1)))
        self.d0_scale.pack(side="left")
        ttk.Spinbox(d0_inner, textvariable=self.d0_var, from_=-200.0, to=500.0,
                    increment=0.5, width=8).pack(side="left", padx=6)
        self.d0_hint = ttk.Label(fw_frame, text="", foreground="gray")
        self.d0_hint.grid(row=1, column=1, columnspan=2, sticky="w", padx=8)

        self.max_bar_var = tk.DoubleVar(value=_DEFAULT_MAX_BAR_PCT)
        self.max_bar_var.trace_add("write", lambda *_: (self._update_command(),
                                                        self._update_max_bar_hint(),
                                                        self._schedule_preview()))
        ttk.Label(fw_frame, text="Max. Balkenbreite (%):").grid(
            row=2, column=0, sticky="w", **pad)
        self.max_bar_spin = ttk.Spinbox(fw_frame, textvariable=self.max_bar_var,
                                        from_=MAX_BAR_PCT_MIN, to=MAX_BAR_PCT_MAX,
                                        increment=0.5, width=6)
        self.max_bar_spin.grid(row=2, column=1, sticky="w", **pad)
        self.max_bar_hint = ttk.Label(fw_frame, text="", foreground="gray")
        self.max_bar_hint.grid(row=2, column=2, sticky="w", padx=4)

        self.max_bar_off_var = tk.BooleanVar(value=False)
        self.max_bar_off_var.trace_add("write", lambda *_: (self._on_max_bar_off(),
                                                            self._update_command(),
                                                            self._update_max_bar_hint(),
                                                            self._schedule_preview()))
        ttk.Checkbutton(fw_frame, text="Deckelung ganz abschalten",
                        variable=self.max_bar_off_var).grid(
            row=3, column=1, columnspan=2, sticky="w", padx=8)

        self.smoothing_var = tk.IntVar(value=12)
        self.smoothing_var.trace_add("write", lambda *_: (self._update_command(),
                                                          self._schedule_preview()))
        ttk.Label(fw_frame, text="Glättung (Frames):").grid(row=4, column=0, sticky="w", **pad)
        ttk.Spinbox(fw_frame, textvariable=self.smoothing_var, from_=1, to=120,
                    increment=1, width=6).grid(row=4, column=1, sticky="w", **pad)
        ttk.Label(fw_frame, text="Balken erscheinen sofort, gleiten über N Frames aus",
                  foreground="gray").grid(row=4, column=2, sticky="w", padx=4)

        # ── Ausgabe ──
        out_frame = ttk.LabelFrame(left_col, text="Ausgabe")
        out_frame.grid(row=2, column=0, sticky="ew", **pad)
        out_frame.columnconfigure(1, weight=1)

        self.format_var = tk.StringVar(value="lr")
        self.format_var.trace_add("write", lambda *_: self._update_command())
        ttk.Label(out_frame, text="Layout:").grid(row=0, column=0, sticky="w", **pad)
        ttk.Combobox(out_frame, textvariable=self.format_var, values=FORMAT_CHOICES,
                     state="readonly", width=12).grid(row=0, column=1, sticky="w", **pad)
        ttk.Label(out_frame, text="ProRes 4444 mit Alpha (.mov) — muss zum Stereovideo passen",
                  foreground="gray").grid(row=0, column=2, sticky="w", padx=4)

        ttk.Label(out_frame, text="Prefix:").grid(row=1, column=0, sticky="w", **pad)
        self.output_var = tk.StringVar()
        self.output_var.trace_add("write", lambda *_: self._update_command())
        ttk.Entry(out_frame, textvariable=self.output_var, width=52).grid(
            row=1, column=1, columnspan=2, sticky="ew", **pad)

        # ── Vorschau (rechte Spalte) ──
        prev_frame = ttk.LabelFrame(self, text="Vorschau")
        prev_frame.grid(row=0, column=1, sticky="new", **pad)
        prev_frame.columnconfigure(0, weight=1)

        # tk.Canvas statt tk.Label: bei einem Label ohne Bild zählen width/height
        # in ZEICHEN und ZEILEN, ein Platzhalter mit width=640 forderte darum
        # gut 5700 px an und sprengte das Fenster. Beim Canvas sind es Pixel.
        self.preview_canvas = tk.Canvas(prev_frame, background="#202020",
                                        width=PREVIEW_MAX_W, height=PREVIEW_MAX_H,
                                        highlightthickness=0)
        self.preview_canvas.grid(row=0, column=0, columnspan=3, padx=6, pady=4)
        self._preview_item = self.preview_canvas.create_image(
            PREVIEW_MAX_W // 2, PREVIEW_MAX_H // 2, anchor="center")

        self.frame_var = tk.IntVar(value=0)
        self.frame_var.trace_add("write", lambda *_: self._schedule_preview())
        self.frame_scale = ttk.Scale(prev_frame, variable=self.frame_var, from_=0, to=0,
                                     command=lambda v: self.frame_var.set(int(float(v))))
        self.frame_scale.grid(row=1, column=0, sticky="ew", padx=6, pady=4)
        self.frame_label = ttk.Label(prev_frame, text="Frame 0", width=14)
        self.frame_label.grid(row=1, column=1, padx=4)
        self.eye_var = tk.StringVar(value="L")
        self.eye_var.trace_add("write", lambda *_: self._schedule_preview())
        eye_inner = ttk.Frame(prev_frame)
        eye_inner.grid(row=1, column=2, padx=6)
        ttk.Radiobutton(eye_inner, text="L", variable=self.eye_var,
                        value="L").pack(side="left")
        ttk.Radiobutton(eye_inner, text="R", variable=self.eye_var,
                        value="R").pack(side="left")

        self.preview_status = ttk.Label(prev_frame, text="—", foreground="gray")
        self.preview_status.grid(row=2, column=0, columnspan=3, sticky="w", padx=6, pady=(0, 6))

        # ── Befehl ──
        cmd_frame = ttk.LabelFrame(left_col, text="Befehl")
        cmd_frame.grid(row=3, column=0, sticky="ew", **pad)
        cmd_frame.columnconfigure(0, weight=1)
        self.cmd_text = tk.Text(cmd_frame, height=3, wrap="word", state="disabled",
                                font=("Menlo", 11), background="#f0f0f0")
        self.cmd_text.grid(row=0, column=0, sticky="ew", padx=6, pady=4)

        # ── Fortschritt + Start ──
        prog_frame = ttk.LabelFrame(left_col, text="Fortschritt")
        prog_frame.grid(row=4, column=0, sticky="ew", **pad)
        prog_frame.columnconfigure(0, weight=1)
        self.progress_var = tk.DoubleVar(value=0.0)
        ttk.Progressbar(prog_frame, mode="determinate", maximum=100.0,
                        variable=self.progress_var).grid(
            row=0, column=0, sticky="ew", padx=8, pady=(6, 2))
        self.progress_text_var = tk.StringVar(value="Bereit.")
        ttk.Label(prog_frame, textvariable=self.progress_text_var).grid(
            row=1, column=0, sticky="w", padx=8, pady=(0, 6))

        btn_frame = ttk.Frame(left_col)
        btn_frame.grid(row=5, column=0, sticky="e", **pad)
        self.run_button = ttk.Button(btn_frame, text="▶  Ausführen", command=self._run)
        self.run_button.pack(side="right", padx=4)

        # ── Log ──
        log_frame = ttk.LabelFrame(left_col, text="Log")
        log_frame.grid(row=6, column=0, sticky="nsew", **pad)
        log_frame.columnconfigure(0, weight=1)
        log_frame.rowconfigure(0, weight=1)
        left_col.rowconfigure(6, weight=1)
        self.log_text = tk.Text(log_frame, height=8, wrap="word", width=60,
                                font=("Menlo", 11), state="disabled")
        scrollbar = ttk.Scrollbar(log_frame, command=self.log_text.yview)
        self.log_text.configure(yscrollcommand=scrollbar.set)
        self.log_text.grid(row=0, column=0, sticky="nsew", padx=(6, 0), pady=4)
        scrollbar.grid(row=0, column=1, sticky="ns", pady=4, padx=(0, 4))

        if PREVIEW_IMPORT_ERROR is not None:
            env_python = _env_python() or "<conda-env>/bin/python"
            self.preview_status.configure(
                text=f"Vorschau nicht verfügbar ({PREVIEW_IMPORT_ERROR}) — "
                     f"GUI läuft unter {sys.executable}. "
                     f"Stattdessen starten mit: {env_python} {Path(__file__).name}",
                foreground="red")

    def _on_max_bar_off(self):
        """Bei abgeschalteter Deckelung ist der Prozentwert bedeutungslos — Feld sperren."""
        self.max_bar_spin.configure(
            state="disabled" if self.max_bar_off_var.get() else "normal")

    def _max_bar_pct(self):
        """Wirksamer Prozentwert: der Regler, oder das Maximum bei 'Deckelung aus'."""
        if self.max_bar_off_var.get():
            return MAX_BAR_PCT_MAX
        return float(self.max_bar_var.get())

    def _update_max_bar_hint(self):
        """Deckelung in Pixeln der aktuellen Clipbreite anzeigen.

        Die Pixelzahl ist die Größe, die man am Bild beurteilt; die Prozentangabe
        allein sagt wenig.
        """
        try:
            pct = self._max_bar_pct()
        except (tk.TclError, ValueError):
            return
        if self.max_bar_off_var.get():
            text = "aus — der Balken folgt der gemessenen Verletzung ungebremst"
        elif self._clip is not None:
            text = f"= {int(self._clip.width * pct / 100.0)} px bei {self._clip.width} px Breite"
        else:
            text = "% der Bildbreite je Kante — breiter deckt mehr Verletzung ab"
        self.max_bar_hint.configure(text=text)

    def _status_row(self, parent, row, label):
        ttk.Label(parent, text=label).grid(row=row, column=0, sticky="w", padx=8, pady=4)
        value = ttk.Label(parent, text="—", foreground="gray")
        value.grid(row=row, column=1, columnspan=2, sticky="w", padx=8, pady=4)
        return value

    # ── Eingaben ─────────────────────────────────────────────────────────────

    def _browse_left(self):
        path = filedialog.askopenfilename(
            title="Linkes Auge wählen",
            filetypes=[("Videodateien", "*.mp4 *.mov *.mkv"), ("Alle Dateien", "*.*")]
        )
        if path:
            self.left_var.set(path)

    def _on_left_change(self):
        self._clip = None
        left = self.left_var.get().strip()
        if not left or PREVIEW_IMPORT_ERROR is not None or not Path(left).exists():
            for lbl in (self.right_label, self.depth_label, self.scale_label):
                lbl.configure(text="—", foreground="gray")
            self._update_command()
            return

        try:
            clip = Clip(Path(left))
        except (OSError, subprocess.SubprocessError, ValueError) as exc:
            self.right_label.configure(text=f"Fehler: {exc}", foreground="red")
            self._update_command()
            return

        self._clip = clip
        self._set_status(self.right_label, clip.right, "nicht gefunden")
        self._set_status(self.depth_label, clip.depth, "nicht gefunden")
        if clip.scale is not None:
            self.scale_label.configure(
                text=f"{clip.scale_path.name}  ({clip.scale.lo:.1f}…{clip.scale.hi:.1f} px "
                     f"@ {clip.scale.eye_width}×{clip.scale.eye_height})",
                foreground="black")
            self.d0_scale.configure(to=max(10.0, clip.scale.hi))
            self.d0_hint.configure(
                text=f"Alles mit Disparität über d0 steht vor der Leinwand. "
                     f"Clip-Bereich: {clip.scale.lo:.1f}…{clip.scale.hi:.1f} px")
        elif clip.scale_error:
            self.scale_label.configure(text=clip.scale_error, foreground="red")
        else:
            self.scale_label.configure(
                text="nicht gefunden — Tiefenkarte mit stereo-depth "
                     "--norm-mode fixed neu rendern", foreground="red")

        if not self.output_var.get().strip():
            self.output_var.set(str(clip.left.parent / f"{clip.base}_fwoverlay"))

        self._update_max_bar_hint()
        self.frame_scale.configure(to=max(0, clip.n_frames - 1))
        self.frame_var.set(0)
        self._update_command()
        self._schedule_preview()

    def _set_status(self, label, path, missing):
        label.configure(text=path.name if path else missing,
                        foreground="black" if path else "red")

    # ── Vorschau ─────────────────────────────────────────────────────────────

    def _schedule_preview(self):
        """Slider-Bewegungen entprellen — sonst startet jeder Zwischenwert einen Lauf."""
        self.frame_label.configure(text=f"Frame {self.frame_var.get()}")
        if self._preview_job is not None:
            self.after_cancel(self._preview_job)
        self._preview_job = self.after(PREVIEW_DEBOUNCE_MS, self._start_preview)

    def _start_preview(self):
        self._preview_job = None
        clip = self._clip
        if clip is None or not clip.ready:
            return

        self._preview_seq += 1
        seq = self._preview_seq
        try:
            worker = PreviewWorker(clip, int(self.frame_var.get()),
                                   float(self.d0_var.get()),
                                   int(self.smoothing_var.get()),
                                   self.eye_var.get(),
                                   self._max_bar_pct())
        except (tk.TclError, ValueError):
            return   # halb eingetippter Zahlenwert im Spinbox-Feld

        def _work():
            try:
                image, status = worker.run()
            except (OSError, ValueError, subprocess.SubprocessError) as exc:
                image, status = None, f"Vorschau fehlgeschlagen: {exc}"
            # Nur das jüngste Ergebnis zeigen — ältere Läufe sind überholt.
            self.after(0, lambda: self._show_preview(seq, image, status))

        threading.Thread(target=_work, daemon=True).start()

    def _show_preview(self, seq, image, status):
        if seq != self._preview_seq:
            return
        self.preview_status.configure(
            text=status, foreground="red" if image is None else "gray")
        if image is None:
            return
        photo = ImageTk.PhotoImage(Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB)))
        self._preview_photo = photo         # Referenz halten, sonst wird sie eingesammelt
        # Der Canvas behält seine feste Größe (PREVIEW_MAX_W × PREVIEW_MAX_H), damit
        # das Fensterlayout beim Bildwechsel nicht springt; das Bild sitzt mittig.
        self.preview_canvas.itemconfigure(self._preview_item, image=photo)
        self.preview_canvas.coords(self._preview_item,
                                   PREVIEW_MAX_W // 2, PREVIEW_MAX_H // 2)

    # ── Befehl ───────────────────────────────────────────────────────────────

    def _build_command(self):
        left = self.left_var.get().strip()
        if not left:
            return []
        cmd = [BINARY, "-l", left]
        clip = self._clip
        if clip is not None:
            if clip.right:
                cmd += ["--right", str(clip.right)]
            if clip.depth:
                cmd += ["--depth", str(clip.depth)]
            if clip.scale_path:
                cmd += ["--disp-scale", str(clip.scale_path)]
        output = self.output_var.get().strip()
        if output:
            cmd += ["-o", output]
        cmd += ["--format", self.format_var.get()]
        try:
            cmd += ["--convergence-px", f"{float(self.d0_var.get()):.2f}"]
            cmd += ["--max-bar-pct", f"{self._max_bar_pct():g}"]
            cmd += ["--smoothing", str(int(self.smoothing_var.get()))]
        except (tk.TclError, ValueError):
            return []
        return cmd

    def _update_command(self):
        cmd = self._build_command()
        self.cmd_text.configure(state="normal")
        self.cmd_text.delete("1.0", "end")
        if cmd:
            self.cmd_text.insert("end", " ".join(
                f'"{c}"' if " " in c else c for c in cmd))
        self.cmd_text.configure(state="disabled")

    # ── Fortschritt ──────────────────────────────────────────────────────────

    def _reset_progress(self):
        self._prog_frames_t0 = None
        self._prog_rate = None

    def _parse_progress(self, line):
        """Werte eine Ausgabezeile aus; True = reine tqdm-Zeile, nicht fürs Log."""
        stripped = line.rstrip("\n")
        if "|" not in stripped or "%" not in stripped:
            return False
        # ' 12%|█▏  | 3/26 [00:00<...'  — tqdm schreibt mit \r, Python macht \n daraus.
        try:
            counts = stripped.split("|")[2].split("[")[0].strip()
            cur, total = (int(x) for x in counts.split("/"))
        except (IndexError, ValueError):
            return False

        now = time.monotonic()
        if self._prog_frames_t0 is None:
            # Erste tqdm-Zeile: ab hier läuft die Frame-Schleife. Alles davor
            # (Probing, Öffnen) darf die Restzeit nicht aufblähen.
            self._prog_frames_t0 = now
        elif cur > 0:
            rate = (now - self._prog_frames_t0) / cur
            self._prog_rate = (rate if self._prog_rate is None
                               else 0.7 * self._prog_rate + 0.3 * rate)

        frac = cur / total if total else 0.0
        self.progress_var.set(frac * 100.0)
        text = f"Frame {cur}/{total}"
        if self._prog_rate and total > cur:
            text += f" — noch {_format_eta(self._prog_rate * (total - cur))}"
        self.progress_text_var.set(text)
        return True

    def _append_log(self, text):
        self.log_text.configure(state="normal")
        self.log_text.insert("end", text)
        self.log_text.see("end")
        self.log_text.configure(state="disabled")

    def _on_output_line(self, line):
        if not self._parse_progress(line):
            self._append_log(line)

    # ── Beenden und Ausführen ────────────────────────────────────────────────

    def _on_close(self):
        """Parameter sichern und Fenster schließen."""
        save_settings(self, SETTINGS_FILE, SETTINGS)
        self.destroy()

    def _run(self):
        cmd = self._build_command()
        if not cmd:
            self._append_log("❌ Kein linkes Auge ausgewählt.\n")
            return
        if self._clip is not None and not self._clip.ready:
            self._append_log("❌ Rechtes Auge, Tiefenkarte oder Disparitäts-Skala fehlt.\n")
            return

        save_settings(self, SETTINGS_FILE, SETTINGS)
        self.log_text.configure(state="normal")
        self.log_text.delete("1.0", "end")
        self.log_text.configure(state="disabled")
        self._reset_progress()
        self.progress_var.set(0.0)
        self.progress_text_var.set("Vorbereitung …")
        self.run_button.configure(state="disabled")
        self._append_log(f"▶ {Path(self.left_var.get()).name}\n\nBinary: {BINARY}\n\n")

        def _worker():
            try:
                proc = subprocess.Popen(cmd, stdout=subprocess.PIPE,
                                        stderr=subprocess.STDOUT, text=True, bufsize=1)
                for line in proc.stdout:
                    self.after(0, self._on_output_line, line)
                proc.wait()
                status = ("✅ Fertig." if proc.returncode == 0
                          else f"❌ Fehler (Code {proc.returncode}).")
            except OSError as exc:
                status = f"❌ {exc}"
            self.after(0, self._finish_run, status)

        threading.Thread(target=_worker, daemon=True).start()

    def _finish_run(self, status):
        self._append_log(f"\n{status}\n")
        self.progress_text_var.set(status)
        if status.startswith("✅"):
            self.progress_var.set(100.0)
        self.run_button.configure(state="normal")


if __name__ == "__main__":
    _reexec_in_env()          # kehrt nicht zurück, wenn ein Neustart nötig ist
    FwOverlayGUI().mainloop()
