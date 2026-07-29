#!/usr/bin/env python3
"""Einfache tkinter-Oberfläche für depth2stereo.sh"""

import os
import signal
import subprocess
import threading
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, ttk

SCRIPT = Path(__file__).parent / "depth2stereo.sh"

INPAINTING_CHOICES = ["geometric", "none", "lama",
                      "row_flow", "row_flow_v3_sym",
                      "mlbw_l2", "mlbw_l2s", "mlbw_l4", "mlbw_l4s",
                      "forward_inpaint", "mlbw_inpaint"]
FORMAT_CHOICES = ["half-sbs", "full-sbs", "top-bottom", "anaglyph", "lr"]
ANAGLYPH_CHOICES = ["dubois", "half-color", "color", "gray", "amber-blue", "wimmer"]
SYNTHETIC_CHOICES = ["both", "right", "left"]
DEPTH_NEAR_CHOICES = ["white", "black"]
NORM_MODE_CHOICES = ["global", "none"]
CONVERGENCE_MODE_CHOICES = ["constant", "sod_v1"]

ML_INPAINT_METHODS = {"forward_inpaint", "mlbw_inpaint"}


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
        self._on_format_change()
        self._on_inpainting_change()
        self._on_convergence_mode_change()
        self._on_floating_window_change()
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
                       values=["0", "0.03125", "0.0625", "0.09375", "0.125",
                               "0.15625", "0.1875", "0.21875", "0.25"],
                       state="readonly", width=10))

        self.max_width_var = tk.StringVar(value="")
        self.max_width_var.trace_add("write", lambda *_: self._update_command())
        self._row(stereo, 10, "Max Width (px):", ttk.Entry,
                  dict(textvariable=self.max_width_var, width=8))
        ttk.Label(stereo, text="(leer = keine Begrenzung)", foreground="gray").grid(
            row=10, column=2, sticky="w", padx=4)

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

        # ── Ausgabe-Log (volle Breite) ──
        out_frame = ttk.LabelFrame(self, text="Ausgabe")
        out_frame.grid(row=4, column=0, columnspan=2, sticky="nsew", **pad)
        out_frame.columnconfigure(0, weight=1)
        out_frame.rowconfigure(0, weight=1)
        self.rowconfigure(4, weight=1)

        self.output_text = tk.Text(out_frame, height=14, wrap="word",
                                   font=("Menlo", 11), state="disabled")
        scrollbar = ttk.Scrollbar(out_frame, command=self.output_text.yview)
        self.output_text.configure(yscrollcommand=scrollbar.set)
        self.output_text.grid(row=0, column=0, sticky="nsew", padx=(6, 0), pady=4)
        scrollbar.grid(row=0, column=1, sticky="ns", pady=4, padx=(0, 4))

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
            try:
                child.configure(state="normal" if is_ml_inpaint else "disabled")
            except tk.TclError:
                pass

    def _on_convergence_mode_change(self):
        # Die EMA-Glättung greift nur bei der automatischen Konvergenz.
        state = "normal" if self.convergence_mode_var.get() == "sod_v1" else "disabled"
        self.convergence_ema_spin.configure(state=state)

    def _on_floating_window_change(self):
        state = "normal" if self.floating_window_var.get() else "disabled"
        self.fw_smoothing_spin.configure(state=state)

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
        if self.inpainting_var.get() in ML_INPAINT_METHODS:
            cmd += ["--inner-dilation", str(self.inner_dilation_var.get())]
            cmd += ["--outer-dilation", str(self.outer_dilation_var.get())]
            if self.inpaint_model_var.get().strip():
                cmd += ["--inpaint-model", self.inpaint_model_var.get().strip()]
        if self.floating_window_var.get():
            cmd += ["--floating-window", "--fw-smoothing", str(self.fw_smoothing_var.get())]
        return cmd

    def _update_command(self):
        cmd = self._build_command()
        self.cmd_text.configure(state="normal")
        self.cmd_text.delete("1.0", "end")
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

    def _run(self):
        cmd = self._build_command()
        if not cmd:
            label = "Verzeichnis" if self.batch_mode.get() else "Videodatei"
            self._append_output(f"❌ Kein {label} ausgewählt.\n")
            return

        self._cancelled = False
        self.run_btn.configure(state="disabled")
        self.output_text.configure(state="normal")
        self.output_text.delete("1.0", "end")
        self.output_text.configure(state="disabled")
        mode_label = "Batch" if self.batch_mode.get() else "Einzeldatei"
        self._append_output(f"▶ {mode_label}: {Path(cmd[1]).name} …\n\n")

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
                    self.after(0, self._append_output, line)
                proc.wait()
                if self._cancelled:
                    status = "⏹ Abgebrochen."
                else:
                    status = "✅ Fertig." if proc.returncode == 0 else f"❌ Fehler (Code {proc.returncode})."
                self.after(0, self._append_output, f"\n{status}\n")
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
