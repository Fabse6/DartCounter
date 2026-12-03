# DartCounter

Dartzähler mit automatischer Pfeilerkennung per Kamera.

```
 Raspberry Pi (Kamera über der Scheibe)          PC
 ┌────────────────────────────┐   MJPEG    ┌──────────────────────────────────────┐
 │ pi/camera_stream.py        │ ─────────▶ │ pc/app.py                            │
 │ nur Aufnahme, Port 8090    │  (Netz /   │  • Pfeilerkennung (dartcam/, OpenCV, │
 │ startet beim Booten        │  Tailscale)│    neuronales Netz TipNet)           │
 └────────────────────────────┘            │  • Spiel: 501, Cricket, Statistiken  │
                                           │  • eigenes Fenster (pywebview)       │
                                           │  • auch im Browser: :8000/dart       │
                                           └──────────────────────────────────────┘
```

Der Pi nimmt nur noch auf (Hardware-MJPEG, kaum Last). Alles Rechenintensive läuft auf dem PC.

## PC

```sh
cd pc
./start.sh            # Linux/macOS – legt beim ersten Mal .venv an
start.bat             # Windows
```

Optionen: `--browser` (im Browser statt eigenem Fenster), `--server` (nur Server, z. B. iPad als
Anzeige), `--no-camera` (nur manuelle Eingabe).

Andere Geräte im Netz (iPad, Handy) öffnen `http://<pc>:8000/dart`.

Unter Linux nutzt das Fenster GTK/WebKit aus dem System (`python3-gi`, `gir1.2-webkit2-4.1`),
deshalb wird `.venv` mit `--system-site-packages` angelegt. Unter Windows nutzt pywebview Edge WebView2.

### Kamera einrichten

Im Menü **Kamera einrichten**:
- **Stream-Adresse**: `http://<pi>:8090/stream.mjpg`. Die Tailscale-Adresse des Pi ist fest
  (z. B. `http://100.70.106.3:8090/stream.mjpg`), im Heimnetz geht auch die LAN-Adresse.
- **Kalibrieren**: die vier Punkte 20/6/3/11 am äußeren Doppelring anklicken, danach justiert
  sich die Kalibrierung selbst am Bild fein.
- **Bild drehen**: z. B. 180°, wenn die Kamera kopfüber hängt.

Die Kalibrierung wird beim Spielen automatisch nachgeführt. Die Kamera verrutscht beim
Einschlagen und Pfeileziehen meist etwas.

Lokale Daten (nicht im Repo): `pc/players.db` (Spieler, Statistiken, Spielstand),
`pc/dartcam/config.json` (Einstellungen, Kalibrierung), `pc/dartcam/records/` (erkannte Würfe
als Bilder, zum Nachtrainieren).

### Korrekturen = Trainingsdaten

Jeder erkannte Pfeil wird mit Bild gespeichert. Beim Eintragen einer Aufnahme wird pro Pfeil ein
Label geschrieben (`records/<zeit>.label.json`, gesammelt in `records/labels.jsonl`):
**bestätigt** (nicht geändert), **korrigiert** (erkannt vs. richtig), **kein Pfeil** (gelöscht)
oder **verpasst** (von Hand ergänzt). Gelabelte Würfe werden nie gelöscht, von den übrigen
bleiben die letzten 1500 (`DARTCAM_RECORD_KEEP`).

### Erkennung in Kürze

1. Differenzbild zum letzten ruhigen Bild, vorher wird das Wackeln der Kamera herausgerechnet
   (ECC-Ausrichtung, damit wird auch die Kalibrierung nachgeführt).
2. Größte Änderung = neuer Pfeil. Abgerissene Teile von Schaft und Barrel werden entlang der
   Pfeilachse eingesammelt.
3. Spitze = Ende Richtung Fluchtpunkt der Scheibennormalen (aus der Kalibrierung berechnet).
4. TipNet (`dartcam/models/tipnet.onnx`, mit synthetischen Bildern trainiert, siehe
   `tools/tipnet`) verfeinert die Spitze.
5. Pfeileziehen wird erkannt, wenn die Scheibe wieder wie leer aussieht. Einzeln gezogene
   Pfeile werden als „gezogen“ erkannt (nicht als neuer Wurf).
6. Verdeckte Pfeile: Liegt die Spitze eines neuen Pfeils dicht an einem steckenden Pfeil oder
   ist das Netz unsicher, wird er mit „?“ markiert. Nach der Aufnahme kommt die Aufforderung,
   zuerst den verdeckenden Pfeil zu ziehen. Danach wird der Pfeil ohne Verdeckung nachgemessen
   und der Wert übernommen (außer er wurde schon von Hand korrigiert).

### Tests

```sh
cd pc && .venv/bin/python -m pytest -q
```

### Netz nachtrainieren (optional)

```sh
pip install -r requirements-train.txt
python tools/tipnet/synth.py --out data/tipnet --count 60000
python tools/tipnet/train.py --data data/tipnet --epochs 16
python tools/tipnet/eval_records.py dartcam/records
```

## Raspberry Pi

Kamera am CSI-Anschluss. Die Freenove-Kamera hat einen **IMX219**-Sensor, in
`/boot/firmware/config.txt` daher:

```
camera_auto_detect=0
dtoverlay=imx219
```

Stream einrichten (startet danach bei jedem Booten automatisch):

```sh
cd pi && sudo ./install.sh
```

Prüfen: `http://<pi>:8090/` zeigt das Livebild, `http://<pi>:8090/status` Bilder pro Sekunde.
Dienst: `sudo systemctl status dartcam-stream`, Log: `journalctl -u dartcam-stream`.
