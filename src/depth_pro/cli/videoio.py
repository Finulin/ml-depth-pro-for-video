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


def probe_dimensions(path: str) -> tuple[int, int]:
    """(Breite, Höhe) des ersten Videostreams."""
    result = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "v:0",
         "-show_entries", "stream=width,height", "-of", "csv=p=0", str(path)],
        capture_output=True, text=True, check=True
    )
    w, h = map(int, result.stdout.strip().split(","))
    return w, h


def probe_frame_count(path: str) -> int:
    """Framezahl eines Videos ermitteln (nb_frames, sonst Pakete zählen)."""
    probe = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "v:0",
         "-show_entries", "stream=nb_frames", "-of", "csv=p=0", str(path)],
        capture_output=True, text=True, check=True
    )
    value = probe.stdout.strip().rstrip(",")
    if value.isdigit() and int(value) > 0:
        return int(value)
    probe = subprocess.run(
        ["ffprobe", "-v", "error", "-count_packets", "-select_streams", "v:0",
         "-show_entries", "stream=nb_read_packets", "-of", "csv=p=0", str(path)],
        capture_output=True, text=True, check=True
    )
    value = probe.stdout.strip().rstrip(",")
    return int(value) if value.isdigit() else 0


def rgb_frame_stream(path: str, w: int, h: int):
    """BGR-Frames (H, W, 3) uint8 sequenziell aus dem Video streamen."""
    cmd = ["ffmpeg", "-v", "error", "-i", str(path), "-f", "rawvideo",
           "-pix_fmt", "bgr24", "pipe:1"]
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
        self.path = Path(path)
        self.is_npz = self.path.suffix == ".npz"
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

    def frames(self):
        """Neuer sequenzieller Durchlauf; liefert (H, W) float32 in Nah=0/Fern=1-Konvention."""
        if self.is_npz:
            yield from self._npz_frames()
        else:
            yield from self._video_frames()

    def _npz_frames(self):
        nbytes = self.height * self.width * self._dtype.itemsize
        with zipfile.ZipFile(str(self.path)) as zf:
            with zf.open(self._member) as fh:
                _read_npy_header(fh)
                for _ in range(self.n_frames):
                    buf = read_exact(fh, nbytes)
                    if len(buf) < nbytes:
                        break
                    yield np.frombuffer(buf, dtype=self._dtype).reshape(
                        self.height, self.width).astype(np.float32)

    def _video_frames(self):
        cmd = ["ffmpeg", "-v", "error", "-i", str(self.path),
               "-f", "rawvideo", "-pix_fmt", "gray16be", "pipe:1"]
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
