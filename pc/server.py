"""Web-Server des DartCounters (FastAPI): Lobby, 501, Cricket, Statistiken, Kamera.

Wird normalerweise von app.py gestartet (mit eigenem Fenster). Die Seiten sind auch im
Browser erreichbar, z. B. vom iPad: http://<pc>:8000/dart
"""

import asyncio
import os
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request, WebSocket, WebSocketDisconnect
from fastapi.responses import HTMLResponse, RedirectResponse
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel

from camera_routes import create_camera_router
from dartlogic import dartgame

BASE_DIR = Path(__file__).resolve().parent
os.chdir(BASE_DIR)  # players.db, dartcam/config.json usw. liegen neben dem Programm

app = FastAPI(title="DartCounter")
templates = Jinja2Templates(directory=str(BASE_DIR / "templates"))

game = dartgame()

# Offene Spiel-WebSockets, damit Kamera-Würfe an alle Geräte gehen
game_clients = set()
app.include_router(create_camera_router(game, templates, game_clients))


class StartGameData(BaseModel):
    players: list[str]
    legs_to_win: int = 1
    mode: str = "501"


# --- SEITEN ---

@app.get("/")
async def get_index():
    return RedirectResponse("/dart")


@app.get("/dart", response_class=HTMLResponse)
async def get_dart_lobby(request: Request):
    players = game.refresh_players()
    return templates.TemplateResponse(
        request=request,
        name="index.html",
        context={"players": players, "saved_game": game.get_saved_game_summary()},
    )


@app.get("/stats", response_class=HTMLResponse)
async def get_player_statistics(request: Request):
    return templates.TemplateResponse(
        request=request,
        name="statistics.html",
        context={"player_statistics": game.player_db.get_player_statistics()},
    )


@app.get("/dart/game", response_class=HTMLResponse)
async def get_game_page(request: Request):
    return templates.TemplateResponse(request=request, name="game.html")


@app.get("/dart/cricket", response_class=HTMLResponse)
async def get_cricket_page(request: Request):
    return templates.TemplateResponse(request=request, name="cricket.html")


# --- WEBSOCKETS ---

@app.websocket("/ws")
async def websocket_lobby(websocket: WebSocket):
    await websocket.accept()
    try:
        while True:
            data = await websocket.receive_json()
            if data.get("action") == "add_player":
                updated_players = game.add_player(data["name"])
                await websocket.send_json({"type": "player_added", "players": updated_players})
    except WebSocketDisconnect:
        pass


@app.websocket("/ws/game")
async def websocket_game(websocket: WebSocket):
    await websocket.accept()
    game_clients.add(websocket)
    await websocket.send_json(game.get_game_state())
    if game.is_bot_turn():
        await asyncio.sleep(0.2)
        await websocket.send_json(game.resolve_bot_turn())
    try:
        while True:
            data = await websocket.receive_json()
            if data.get("action") == "throw":
                if data.get("shots") is not None:
                    new_state = game.update_score({"shots": data["shots"]})
                else:
                    new_state = game.update_score(data.get("score"))
                await websocket.send_json(new_state)
                if game.is_bot_turn() and not new_state.get("winner"):
                    await asyncio.sleep(0.2)
                    await websocket.send_json(game.resolve_bot_turn())
            if data.get("action") == "checkout_darts":
                try:
                    new_state = game.confirm_checkout(data.get("darts_used"))
                except ValueError as exc:
                    await websocket.send_json({**game.get_game_state(), "error": str(exc)})
                else:
                    await websocket.send_json(new_state)
                    if game.is_bot_turn() and not new_state.get("winner"):
                        await asyncio.sleep(0.2)
                        await websocket.send_json(game.resolve_bot_turn())
            if data.get("action") == "back":
                await websocket.send_json(game.go_back())
    except WebSocketDisconnect:
        pass
    finally:
        game_clients.discard(websocket)


# --- API ---

@app.post("/api/players/delete")
async def delete_player(data: dict):
    name = (data or {}).get("name")
    if not name:
        raise HTTPException(status_code=400, detail="Kein Spielername angegeben.")
    return {"status": "ok", "players": game.delete_player(name)}


@app.post("/api/start-game")
async def start_game(data: StartGameData):
    game.start_game(data.players, data.legs_to_win, data.mode)
    return {"status": "ok"}


@app.delete("/api/game/saved")
async def discard_saved_game():
    game.discard_saved_game()
    return {"status": "ok"}


# HTTPS zusätzlich auf Port 8443, sobald ein Zertifikat in certs/ liegt. Nur nötig, wenn ein
# Handy als Ersatzkamera dienen soll (/dart/camera/handy): Browser geben die Kamera nur über
# HTTPS frei. Selbst signiertes Zertifikat (iPhones brauchen max. 825 Tage + serverAuth):
#   mkdir -p certs && openssl req -x509 -newkey rsa:2048 -sha256 -nodes -days 825 \
#     -keyout certs/key.pem -out certs/cert.pem -subj "/CN=dartcounter" \
#     -addext "subjectAltName=IP:<pc-ip>" -addext "extendedKeyUsage=serverAuth"
CERT_FILE = Path(os.getenv("HTTPS_CERT", "certs/cert.pem"))
KEY_FILE = Path(os.getenv("HTTPS_KEY", "certs/key.pem"))
HTTP_PORT = int(os.getenv("DART_PORT", "8000"))
HTTPS_PORT = int(os.getenv("HTTPS_PORT", "8443"))


def make_servers(host="0.0.0.0"):
    import uvicorn
    servers = [uvicorn.Server(uvicorn.Config(app, host=host, port=HTTP_PORT, reload=False, log_level="warning"))]
    if CERT_FILE.exists() and KEY_FILE.exists():
        servers.append(uvicorn.Server(uvicorn.Config(
            app, host=host, port=HTTPS_PORT, reload=False, log_level="warning",
            ssl_certfile=str(CERT_FILE), ssl_keyfile=str(KEY_FILE),
        )))
        print(f"HTTPS aktiv auf Port {HTTPS_PORT}")
    return servers


async def serve(servers=None):
    servers = servers or make_servers()
    await asyncio.gather(*(server.serve() for server in servers))


if __name__ == "__main__":
    asyncio.run(serve())
