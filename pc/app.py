"""DartCounter – Desktop-App.

Startet die Pfeilerkennung (Bilder vom Raspberry Pi), den Spiel-Server und öffnet ein
eigenes Fenster mit der Oberfläche (dieselbe wie bisher im Browser).

    python app.py              # Fenster (pywebview), sonst Browser
    python app.py --browser    # im Standardbrowser öffnen
    python app.py --server     # nur Server, kein Fenster (z. B. nur iPad/Handy als Anzeige)
    python app.py --no-camera  # ohne Pfeilerkennung (nur manuelle Eingabe)

Andere Geräte im Netz erreichen die Oberfläche unter http://<pc>:8000/dart
"""

from __future__ import annotations

import argparse
import asyncio
import os
import socket
import sys
import threading
import time
import webbrowser
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
os.chdir(BASE_DIR)
sys.path.insert(0, str(BASE_DIR))

TITLE = "DartCounter"


def start_detection():
    try:
        import cv2  # noqa: F401
        import numpy  # noqa: F401
    except ImportError as exc:
        print(f"[dartcam] OpenCV/numpy fehlt ({exc}) – Pfeilerkennung aus, manuelle Eingabe geht weiter.")
        return None
    from dartcam import service
    try:
        return service.start()
    except OSError as exc:
        print(f"[dartcam] Erkennung konnte nicht starten: {exc}")
        return None


def start_server():
    """Spiel-Server in einem eigenen Thread (eigene asyncio-Schleife). Liefert (uvicorn-Server, Port).

    server.py wird erst im Thread importiert: Die Spieler-Datenbank (sqlite) darf nur in
    dem Thread benutzt werden, in dem sie geöffnet wurde.
    """
    holder, ready = {}, threading.Event()

    def run():
        import server
        holder["servers"], holder["port"] = server.make_servers(), server.HTTP_PORT
        ready.set()
        asyncio.run(server.serve(holder["servers"]))

    threading.Thread(target=run, name="uvicorn", daemon=True).start()
    ready.wait(30)
    return holder.get("servers", []), holder.get("port", 8000)


def wait_for_port(port, timeout=20.0):
    deadline = time.time() + timeout
    while time.time() < deadline:
        try:
            with socket.create_connection(("127.0.0.1", port), timeout=0.5):
                return True
        except OSError:
            time.sleep(0.15)
    return False


def lan_address():
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
            s.connect(("192.0.2.1", 80))  # kein echter Verkehr, nur Routing-Auswahl
            return s.getsockname()[0]
    except OSError:
        return "localhost"


def open_window(url) -> bool:
    try:
        import webview
    except ImportError:
        print("pywebview nicht installiert – öffne den Browser. (pip install pywebview)")
        return False
    try:
        webview.create_window(TITLE, url, width=1280, height=860, min_size=(420, 600),
                              background_color="#0f1115", text_select=False)
        webview.start()
        return True
    except Exception as exc:  # kein GUI-Backend (GTK/Qt/WebView2) gefunden
        print(f"Fenster konnte nicht geöffnet werden ({exc}) – öffne den Browser.")
        return False


def block_until_ctrl_c():
    print("Beenden mit Strg+C")
    try:
        while True:
            time.sleep(3600)
    except KeyboardInterrupt:
        pass


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--browser", action="store_true", help="im Standardbrowser statt im eigenen Fenster")
    parser.add_argument("--server", action="store_true", help="nur Server starten, keine Oberfläche öffnen")
    parser.add_argument("--no-camera", action="store_true", help="ohne Pfeilerkennung")
    args = parser.parse_args()

    detection = None if args.no_camera else start_detection()
    servers, port = start_server()
    if not wait_for_port(port):
        sys.exit(f"Server startet nicht (Port {port} belegt?)")
    url = f"http://127.0.0.1:{port}/dart"
    print(f"DartCounter läuft: {url}  (im Netz: http://{lan_address()}:{port}/dart)")

    try:
        if args.server:
            block_until_ctrl_c()
        elif args.browser or not open_window(url):
            webbrowser.open(url)
            block_until_ctrl_c()
    finally:
        for srv in servers:
            srv.should_exit = True
        if detection:
            service, http = detection
            service.running = False
            http.shutdown()
            service._close_camera()
        time.sleep(0.3)


if __name__ == "__main__":
    main()
