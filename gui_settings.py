"""Gemeinsames Gedächtnis der tkinter-GUIs: Parameter sichern und beim Start laden.

Jede GUI beschreibt ihre Parameter in einem dict Attributname -> erlaubte Werte:
Liste = Auswahl, Tupel = Zahlenbereich (min, max), bool/str = beliebiger Wert
dieses Typs. Was beim Laden nicht passt (z. B. eine entfernte Methode), bleibt
auf dem Standardwert der GUI.
"""

import json
import signal
import sys
import tkinter as tk
from pathlib import Path

SETTINGS_DIR = Path.home() / ".config" / "depth-pro-for-video"


def _valid(value, allowed):
    """Prüft einen geladenen Wert gegen seinen Eintrag in der Parameterliste."""
    if isinstance(allowed, list):
        return value in allowed
    if isinstance(allowed, tuple):
        return (isinstance(value, (int, float)) and not isinstance(value, bool)
                and allowed[0] <= value <= allowed[1])
    return isinstance(value, allowed)


def load_settings(app, path, spec):
    """Parameter der letzten Sitzung in die tk-Variablen von app übernehmen."""
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):           # noch keine Datei oder beschädigt
        return
    if not isinstance(data, dict):
        return
    for name, allowed in spec.items():
        if name in data and _valid(data[name], allowed):
            getattr(app, name).set(data[name])


def save_settings(app, path, spec):
    """Aktuelle Parameter sichern; ein Schreibfehler wird nur gemeldet."""
    data = {}
    for name in spec:
        try:
            data[name] = getattr(app, name).get()
        except tk.TclError:
            pass                            # leeres Zahlenfeld → nächstes Mal Standard
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        # Erst daneben schreiben, dann ersetzen: ein Abbruch lässt die alte Datei heil.
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
        tmp.replace(path)
    except OSError as e:
        print(f"Einstellungen nicht gespeichert: {e}", file=sys.stderr)


def bind_quit(app, on_close):
    """Führt alle Wege, die GUI zu beenden, über on_close."""
    app.protocol("WM_DELETE_WINDOW", on_close)
    if app.tk.call("tk", "windowingsystem") == "aqua":
        # Cmd+Q beendet Tk sonst direkt, am WM_DELETE_WINDOW-Handler vorbei.
        app.createcommand("tk::mac::Quit", on_close)
    # Strg+C im Terminal: Tk bringt auf macOS einen eigenen Handler mit, der den
    # Prozess sofort beendet. Erst nach dem Tk-Start ersetzbar.
    signal.signal(signal.SIGINT, lambda *_: on_close())

    def _poll():
        # Hält die Ereignisschleife wach, damit Python Signale zeitnah zustellt.
        app.after(300, _poll)

    _poll()
