#!/usr/bin/env python3
"""Gemeinsame Streaming-Reader für Video- und Tiefenquellen.

Video- und Tiefenclips werden Frame für Frame gelesen statt komplett in den RAM.
Ein 7000-Frame-Clip in 1920×820 wäre als float32-Tiefe über 40 GB und als BGR-RGB
rund 33 GB — das Vollladen hat den Prozess bei langen Sequenzen zuverlässig ins
OOM-Kill laufen lassen.

Liegt in einem eigenen Modul, damit depth2stereo.py und floating_window.py es
teilen können, ohne einen Import-Zyklus zu bauen (depth2stereo.py importiert
compute_fw_edge_widths aus floating_window.py).
"""
import subprocess
import zipfile
from pathlib import Path

import numpy as np


def read_exact(stream, nbytes: int) -> bytes:
    """Genau nbytes lesen; am Stromende weniger (bzw. b'')."""
    chunks = []
    remaining = nbytes
    while remaining > 0:
        chunk = stream.read(remaining)
        if not chunk:
            break
        chunks.append(chunk)
        remaining -= len(chunk)
    return b"".join(chunks)


def ffprobe_entry(path: str, entries: str, *extra_args: str) -> str:
    """Erste nicht-leere Ausgabezeile von ffprobe für -show_entries <entries>.

    ffprobe ab Version 9 listet einen Stream zusätzlich innerhalb seiner
    STREAM_GROUP und gibt ihn damit doppelt aus — aus "1920,696" wird "1920,696",
    Leerzeile, "1920,696". Ältere Versionen lieferten genau eine Zeile. Deshalb
    immer nur die erste Zeile auswerten statt die gesamte Ausgabe zu parsen.
    """
    result = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "v:0",
         "-show_entries", entries, "-of", "csv=p=0", *extra_args, str(path)],
        capture_output=True, text=True, check=True
    )
    for line in result.stdout.splitlines():
        line = line.strip().rstrip(",")
        if line:
            return line
    return ""


def probe_dimensions(path: str) -> tuple[int, int]:
    """(Breite, Höhe) des ersten Videostreams."""
    w, h = map(int, ffprobe_entry(path, "stream=width,height").split(","))
    return w, h


def probe_frame_count(path: str) -> int:
    """Framezahl eines Videos ermitteln (nb_frames, sonst Pakete zählen)."""
    value = ffprobe_entry(path, "stream=nb_frames")
    if value.isdigit() and int(value) > 0:
        return int(value)
    value = ffprobe_entry(path, "stream=nb_read_packets", "-count_packets")
    return int(value) if value.isdigit() else 0


def probe_fps_str(path: str) -> str:
    """Bildrate als ffmpeg-taugliche Zeichenkette ("24/1"), leer wenn unbekannt."""
    return ffprobe_entry(path, "stream=r_frame_rate")


def probe_fps(path: str) -> float:
    """Bildrate eines Videos als float (0.0, wenn nicht ermittelbar)."""
    value = probe_fps_str(path)
    if "/" in value:
        num, den = value.split("/")
        return float(num) / float(den) if float(den) else 0.0
    try:
        return float(value)
    except ValueError:
        return 0.0


def _seek_args(start_frame: int, fps: float):
    """ffmpeg-Eingabeoptionen zum Vorspulen auf ein Frame (leer bei start_frame 0).

    '-ss' VOR '-i' springt schnell und dekodiert ab dem Keyframe vorwärts. Für
    lange Clips ist das der einzige brauchbare Weg; framegenau ist es nicht in
    jedem Container, für eine Vorschau reicht es.
    """
    if start_frame <= 0 or fps <= 0:
        return []
    return ["-ss", f"{start_frame / fps:.6f}"]


def rgb_frame_stream(path: str, w: int, h: int, start_frame: int = 0,
                     count: int = None, fps: float = 0.0):
    """BGR-Frames (H, W, 3) uint8 sequenziell aus dem Video streamen.

    start_frame/fps spulen vor (siehe _seek_args), count begrenzt die Anzahl —
    beides nur für Einzelbild-Zugriffe wie die GUI-Vorschau gedacht.
    """
    cmd = ["ffmpeg", "-v", "error", *_seek_args(start_frame, fps), "-i", str(path)]
    if count is not None:
        cmd += ["-frames:v", str(count)]
    cmd += ["-f", "rawvideo", "-pix_fmt", "bgr24", "pipe:1"]
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE)
    nbytes = w * h * 3
    try:
        while True:
            buf = read_exact(proc.stdout, nbytes)
            if len(buf) < nbytes:
                break
            yield np.frombuffer(buf, dtype=np.uint8).reshape(h, w, 3)
    finally:
        proc.stdout.close()
        proc.wait()


def _read_npy_header(fh):
    """(shape, fortran_order, dtype) aus einem .npy-Stream lesen; Position bleibt am Datenanfang."""
    version = np.lib.format.read_magic(fh)
    if version == (1, 0):
        return np.lib.format.read_array_header_1_0(fh)
    if version == (2, 0):
        return np.lib.format.read_array_header_2_0(fh)
    raise ValueError(f"Nicht unterstützte .npy-Version: {version}")


class DepthSource:
    """Sequenzieller Zugriff auf die Tiefenframes — ohne den Clip komplett in den RAM zu laden.

    ``frames()`` liefert einen frischen Durchlauf Frame für Frame; Mehrfachaufrufe sind
    erlaubt (die globale Normalisierung in depth2stereo.py braucht einen Vorlauf über
    eine Stichprobe).
    """

    def __init__(self, path: Path):
        """Quelle öffnen und Geometrie/Framezahl ermitteln (NPZ-Header bzw. ffprobe)."""
        self.path = Path(path)
        self.is_npz = self.path.suffix == ".npz"
        self._fps = None
        if self.is_npz:
            with zipfile.ZipFile(str(self.path)) as zf:
                names = zf.namelist()
                self._member = "depth.npy" if "depth.npy" in names else names[0]
                with zf.open(self._member) as fh:
                    shape, fortran, dtype = _read_npy_header(fh)
            if fortran or len(shape) != 3:
                raise ValueError(
                    f"NPZ '{self.path}' hat ein unerwartetes Layout (shape={shape}, "
                    f"fortran_order={fortran}) — erwartet wird (N, H, W) in C-Ordnung."
                )
            self.n_frames, self.height, self.width = shape
            self._dtype = dtype
        else:
            self.width, self.height = probe_dimensions(str(self.path))
            self.n_frames = probe_frame_count(str(self.path))

    @property
    def fps(self) -> float:
        """Bildrate der Tiefenquelle (0.0 bei NPZ — dort gibt es keine)."""
        if self._fps is None:
            self._fps = 0.0 if self.is_npz else probe_fps(str(self.path))
        return self._fps

    def frames(self, start: int = 0, count: int = None):
        """Neuer sequenzieller Durchlauf; liefert (H, W) float32 in Nah=0/Fern=1-Konvention.

        start/count schneiden einen Ausschnitt heraus — für Einzelbild-Zugriffe
        wie die GUI-Vorschau. Beim Video wird per '-ss' gesprungen (siehe
        videoio._seek_args), beim NPZ werden die Frames davor überlesen.
        """
        if self.is_npz:
            yield from self._npz_frames(start, count)
        else:
            yield from self._video_frames(start, count)

    def _npz_frames(self, start=0, count=None):
        nbytes = self.height * self.width * self._dtype.itemsize
        limit = self.n_frames if count is None else min(self.n_frames, start + count)
        with zipfile.ZipFile(str(self.path)) as zf:
            with zf.open(self._member) as fh:
                _read_npy_header(fh)
                for idx in range(limit):
                    buf = read_exact(fh, nbytes)
                    if len(buf) < nbytes:
                        break
                    if idx < start:
                        continue
                    yield np.frombuffer(buf, dtype=self._dtype).reshape(
                        self.height, self.width).astype(np.float32)

    def _video_frames(self, start=0, count=None):
        cmd = ["ffmpeg", "-v", "error", *_seek_args(start, self.fps), "-i", str(self.path)]
        if count is not None:
            cmd += ["-frames:v", str(count)]
        cmd += ["-f", "rawvideo", "-pix_fmt", "gray16be", "pipe:1"]
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE)
        nbytes = self.height * self.width * 2
        try:
            while True:
                buf = read_exact(proc.stdout, nbytes)
                if len(buf) < nbytes:
                    break
                arr = np.frombuffer(buf, dtype=">u2").reshape(
                    self.height, self.width).astype(np.float32)
                # Depthmaps liegen als (1 - depth_norm) * 65535 vor — zurückdrehen
                yield 1.0 - arr / 65535.0
        finally:
            proc.stdout.close()
            proc.wait()
