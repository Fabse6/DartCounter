"""Routen für die optionale Kamera-Erkennung (in main.py per include_router eingebunden).

- /ws/camera              Echtzeit: offene Aufnahme, Schalter, Korrekturen
- /api/camera/event       Kamera-Dienst meldet Pfeile/Takeout (nur von localhost)
- /api/camera/...         Durchreichen von Snapshot, Debug-Bild, Config, Kalibrierung
- /dart/camera            Seite für Kalibrierung und Schwellenwerte
- /dart/camera/handy      Handy als Kamera (schickt Bilder an /api/camera/frame, braucht HTTPS)

Abschalten komplett per Umgebungsvariable DARTCAM_FEATURE=0. Ohne laufenden Kamera-Dienst
funktioniert alles weiter, die Oberfläche zeigt nur "Kamera-Dienst nicht erreichbar".
"""

from __future__ import annotations

import asyncio
import json
import os
import urllib.error
import urllib.parse
import urllib.request

from fastapi import APIRouter, HTTPException, Request, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, HTMLResponse, Response
from starlette.concurrency import run_in_threadpool

import voice
from camera_bridge import CameraBridge

SERVICE_URL = os.getenv("DARTCAM_URL", "http://127.0.0.1:8001").rstrip("/")
FEATURE_ENABLED = os.getenv("DARTCAM_FEATURE", "1").strip().lower() not in {"0", "false", "no", "off"}
LOCAL_HOSTS = {"127.0.0.1", "::1", "localhost"}
MAX_FRAME_BYTES = 8 * 1024 * 1024
OFFLINE_MESSAGE = "Kamera-Dienst nicht erreichbar. Läuft dartcam.service?"


def _service_request(path, method="GET", payload=None, timeout=3.0, raw=None, content_type="application/json"):
    data = raw if raw is not None else (json.dumps(payload).encode("utf-8") if payload is not None else None)
    request = urllib.request.Request(
        SERVICE_URL + path, data=data, method=method, headers={"Content-Type": content_type}
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return response.status, response.headers.get("Content-Type", "application/json"), response.read()
    except urllib.error.HTTPError as exc:
        return exc.code, exc.headers.get("Content-Type", "application/json"), exc.read()
    except (urllib.error.URLError, OSError, ValueError):
        return 503, "application/json", json.dumps({"detail": OFFLINE_MESSAGE}).encode("utf-8")


async def _proxy(path, method="GET", payload=None, timeout=3.0):
    if not FEATURE_ENABLED:
        raise HTTPException(status_code=404, detail="Kamera-Funktion ist ausgeschaltet.")
    status, content_type, body = await run_in_threadpool(_service_request, path, method, payload, timeout)
    return Response(content=body, status_code=status, media_type=content_type.split(";")[0])


def create_camera_router(game, templates, game_clients: set) -> APIRouter:
    router = APIRouter()
    bridge = CameraBridge(game, feature_enabled=FEATURE_ENABLED)
    camera_clients: set[WebSocket] = set()
    if FEATURE_ENABLED:
        voice.prepare_in_background()

    async def broadcast(clients, payload):
        for client in list(clients):
            try:
                await client.send_json(payload)
            except Exception:
                clients.discard(client)

    async def broadcast_camera():
        await broadcast(camera_clients, bridge.snapshot())

    async def after_game_change(state):
        """Neuen Spielzustand an alle Spiel-Clients, danach ggf. den Bot spielen lassen."""
        if state:
            await broadcast(game_clients, state)
            if game.is_bot_turn() and not state.get("winner"):
                await asyncio.sleep(0.2)
                await broadcast(game_clients, game.resolve_bot_turn())

    # ------------------------------------------------------------- Seiten

    @router.get("/dart/camera", response_class=HTMLResponse)
    async def camera_page(request: Request):
        # Läuft ein Spiel, führt "Zurück" direkt hinein statt in die Lobby ("Spiel fortsetzen")
        game_url = None
        if game.active_players:
            game_url = "/dart/cricket" if game.mode == "cricket" else "/dart/game"
        return templates.TemplateResponse(request=request, name="camera.html", context={"game_url": game_url})

    @router.get("/dart/camera/handy", response_class=HTMLResponse)
    async def camera_phone_page(request: Request):
        return templates.TemplateResponse(request=request, name="camera_phone.html")

    # -------------------------------------------------------- Kamera-Dienst

    @router.post("/api/camera/event")
    async def camera_event(request: Request, event: dict):
        if request.client and request.client.host not in LOCAL_HOSTS:
            raise HTTPException(status_code=403, detail="Nur der lokale Kamera-Dienst darf Ereignisse senden.")
        if not FEATURE_ENABLED:
            return {"status": "disabled"}
        previous_online = bridge.service_online()
        state = bridge.handle_event(event or {})
        await after_game_change(state)
        if event.get("type") != "status" or state or previous_online != bridge.service_online():
            await broadcast_camera()
        return {"status": "ok"}

    @router.get("/api/voice/{key}.wav")
    async def voice_clip(key: str):
        path = await run_in_threadpool(voice.clip, key)
        if path is None:
            raise HTTPException(404, "Keine Ansage verfügbar.")
        return FileResponse(path, media_type="audio/wav")

    @router.get("/api/camera/status")
    async def camera_status(full: int = 0):
        result = bridge.snapshot()
        if full and FEATURE_ENABLED:
            status, _, body = await run_in_threadpool(_service_request, "/status")
            try:
                result["service_details"] = json.loads(body) if status == 200 else None
            except ValueError:
                result["service_details"] = None
            if status != 200:
                result["service_error"] = OFFLINE_MESSAGE
        return result

    @router.get("/api/camera/snapshot.jpg")
    async def camera_snapshot(overlay: int = 0):
        return await _proxy(f"/snapshot.jpg?overlay={1 if overlay else 0}")

    @router.get("/api/camera/debug.jpg")
    async def camera_debug():
        return await _proxy("/debug.jpg")

    @router.get("/api/camera/score")
    async def camera_score(x: float, y: float):
        return await _proxy("/score?" + urllib.parse.urlencode({"x": x, "y": y}))

    @router.get("/api/camera/config")
    async def camera_config():
        return await _proxy("/config")

    @router.post("/api/camera/config")
    async def camera_config_update(changes: dict):
        return await _proxy("/config", "POST", changes)

    @router.post("/api/camera/calibration")
    async def camera_calibration(data: dict):
        return await _proxy("/calibration", "POST", data, timeout=20.0)

    @router.post("/api/camera/calibration/refine")
    async def camera_calibration_refine():
        return await _proxy("/calibration/refine", "POST", {}, timeout=20.0)

    @router.post("/api/camera/frame")
    async def camera_frame(request: Request):
        """Bild von der Handy-Kamera an den Kamera-Dienst weiterreichen."""
        if not FEATURE_ENABLED:
            raise HTTPException(status_code=404, detail="Kamera-Funktion ist ausgeschaltet.")
        body = await request.body()
        if not body or len(body) > MAX_FRAME_BYTES:
            raise HTTPException(status_code=400, detail="Bild fehlt oder ist zu groß.")
        status, content_type, data = await run_in_threadpool(
            _service_request, "/frame", "POST", None, 3.0, body, "image/jpeg"
        )
        return Response(content=data, status_code=status, media_type=content_type.split(";")[0])

    @router.post("/api/camera/reset")
    async def camera_reset():
        return await _proxy("/reset", "POST", {})

    # ------------------------------------------------------------ Echtzeit

    @router.websocket("/ws/camera")
    async def camera_ws(websocket: WebSocket):
        await websocket.accept()
        camera_clients.add(websocket)
        await websocket.send_json(bridge.snapshot())
        try:
            while True:
                data = await websocket.receive_json()
                action = data.get("action")
                state = None
                try:
                    if action == "toggle":
                        bridge.set_enabled(data.get("enabled"))
                        if bridge.enabled:
                            # Pfeile, die schon stecken, nicht mitzählen
                            await run_in_threadpool(_service_request, "/reset", "POST", {})
                    elif action == "edit":
                        bridge.edit(data.get("index"), data.get("number"), data.get("multiplier"))
                    elif action == "delete":
                        bridge.delete(data.get("index"))
                    elif action == "clear":
                        bridge.clear()
                    elif action == "commit":
                        state = bridge.commit()
                    elif action == "reopen":
                        state = bridge.reopen()
                    # "sync": nur aktuellen Zustand schicken
                except (TypeError, ValueError) as exc:
                    await websocket.send_json({"type": "camera_error", "detail": str(exc)})
                await after_game_change(state)
                await broadcast_camera()
        except WebSocketDisconnect:
            pass
        finally:
            camera_clients.discard(websocket)

    router.bridge = bridge  # für Tests/Debugging
    return router
