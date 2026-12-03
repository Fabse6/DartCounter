#!/bin/sh
# DartCounter starten (Linux/macOS). Legt beim ersten Mal die Umgebung .venv an.
cd "$(dirname "$0")"
if [ ! -x .venv/bin/python ]; then
    # system-site-packages: unter Linux nutzt das Fenster GTK/WebKit aus dem System (python3-gi)
    python3 -m venv --system-site-packages .venv || exit 1
    .venv/bin/pip install -r requirements.txt || exit 1
fi
exec .venv/bin/python app.py "$@"
