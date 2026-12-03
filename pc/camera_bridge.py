"""Verbindet erkannte Kamera-Würfe mit der bestehenden Spiellogik (dartlogic.dartgame).

Die Spiellogik rechnet pro Aufnahme (3 Pfeile), die Kamera liefert einzelne Pfeile.
Diese Klasse sammelt deshalb die Pfeile der aktuellen Aufnahme ("offene Aufnahme"),
lässt sie korrigieren und trägt sie dann über dieselben Aufrufe ein wie die manuelle
Eingabe:  501 -> game.update_score(summe) (+ game.confirm_checkout(n))
          Cricket -> game.update_score({"shots": [...]})

Eingetragen wird beim Takeout (Pfeile ziehen) oder per Knopf. Ist die Aufnahme
vorher vorbei (3 Pfeile, Bust, Checkout), werden weitere Pfeile bis dahin ignoriert.

Verdeckte Pfeile: Meldet die Erkennung einen Pfeil als unsicher (Spitze evtl. unter einem
anderen Pfeil), fordert die Oberfläche nach der Aufnahme auf, zuerst den verdeckenden Pfeil
zu ziehen. Danach misst die Erkennung nach ("removed"-Ereignis) und der Wert wird übernommen,
sofern er nicht schon von Hand korrigiert wurde.

Kein Import von OpenCV/numpy: die App läuft auch ohne Kamera-Paket.
"""

from __future__ import annotations

import time

from dartcam import records
from dartcam.fields import make_segment

CRICKET_TARGETS = {15, 16, 17, 18, 19, 20}
SERVICE_TIMEOUT_SECONDS = 15


class CameraBridge:
    def __init__(self, game, feature_enabled: bool = True):
        self.game = game
        self.feature_enabled = feature_enabled
        self.enabled = False            # Schalter "Kamera an/aus" im Spiel
        self.darts: list[dict] = []     # offene Aufnahme
        self.visit_key = None
        self.closed_by_reopen = False   # nach "Korrigieren" nur noch per Knopf eintragen
        self.last_commit = None         # {"darts": [...], "key": ...} für "Korrigieren"
        self.service_status: dict = {}
        self.service_seen_at = 0.0
        self.last_winner = None
        self.removed: list[dict] = []   # gelöschte Kamera-Pfeile der offenen Aufnahme (Fehlerkennungen)

    # ---------------------------------------------------------------- Zustand

    def _key(self):
        """Ändert sich, sobald sich das Spiel anders als durch die offene Aufnahme ändert."""
        g = self.game
        return (id(g.active_players), len(g.history), g.current_player_index, g.pending_checkout is None)

    def _sync(self):
        key = self._key()
        if key != self.visit_key:
            self.darts = []
            self.removed = []
            self.closed_by_reopen = False
            self.visit_key = key

    def _game_over(self) -> bool:
        g = self.game
        if not g.active_players:
            return True
        if g.mode == "501":
            return any(p.get("legs", 0) >= g.legs_to_win for p in g.active_players)
        return any(g._has_cricket_winner(p) for p in g.active_players)

    def playable(self) -> bool:
        return bool(self.game.active_players) and self.game.pending_checkout is None and not self._game_over()

    def visit_status(self):
        """(fertig?, Grund, Anzahl zählender Pfeile, Summe) der offenen Aufnahme."""
        total = 0
        if self.game.mode == "501" and self.game.active_players:
            remaining = self.game.active_players[self.game.current_player_index]["score"]
            for index, dart in enumerate(self.darts):
                total += dart["score"]
                rest = remaining - total
                if rest == 0:
                    return True, "checkout", index + 1, total
                if rest < 0 or rest == 1:
                    return True, "bust", index + 1, total
        else:
            total = sum(d["score"] for d in self.darts)
        if len(self.darts) >= 3:
            return True, "three_darts", 3, total
        return False, None, len(self.darts), total

    def service_online(self) -> bool:
        return time.time() - self.service_seen_at < SERVICE_TIMEOUT_SECONDS

    def snapshot(self) -> dict:
        self._sync()
        complete, reason, used, total = self.visit_status()
        g = self.game
        player = g.active_players[g.current_player_index]["name"] if g.active_players else None
        state = {
            "type": "camera",
            "feature": self.feature_enabled,
            "enabled": self.enabled,
            "service_online": self.service_online(),
            "service": self.service_status if self.service_online() else {},
            "playable": self.playable(),
            "mode": g.mode,
            "player": player,
            "darts": self.darts,
            "complete": complete or self.closed_by_reopen,
            "reason": reason,
            "counting_darts": used,
            "visit_total": total,
            "can_reopen": self.last_commit is not None and self.last_commit["key"] == self._key(),
            "pull_hint": self.pull_hint() if (complete or self.closed_by_reopen) else None,
            "winner": self.last_winner if self._game_over() else None,
        }
        if g.mode == "501" and g.active_players:
            state["remaining"] = g.active_players[g.current_player_index]["score"]
        return state

    def update_service_status(self, status: dict | None):
        self.service_seen_at = time.time()
        if isinstance(status, dict):
            self.service_status = status

    # -------------------------------------------------------------- Ereignisse

    def handle_event(self, event: dict):
        """Ereignis vom Kamera-Dienst. Liefert einen neuen Spielzustand, falls eingetragen wurde."""
        self.update_service_status(event.get("status"))
        kind = event.get("type")
        if kind == "dart":
            self.add_detected_dart(event.get("number"), event.get("multiplier"), event.get("record"),
                                   dart_id=event.get("dart_id"), uncertain=bool(event.get("uncertain")),
                                   occluders=event.get("occluders") or [])
            return None
        if kind == "removed":
            self.handle_removed(event)
            return None
        if kind == "takeout":
            return self.handle_takeout()
        return None

    def add_detected_dart(self, number, multiplier, record=None, dart_id=None, uncertain=False,
                          occluders=()) -> bool:
        self._sync()
        if not (self.feature_enabled and self.enabled and self.playable()):
            return False
        complete, *_ = self.visit_status()
        if complete or self.closed_by_reopen:
            return False
        try:
            dart = make_segment(number, multiplier)
        except (TypeError, ValueError):
            return False
        self.darts.append({**dart, "source": "camera", "record": record, "detected": dart["label"],
                           "dart_id": dart_id, "uncertain": bool(uncertain), "occluders": list(occluders)})
        return True

    def handle_removed(self, event: dict):
        """Ein einzelner Pfeil wurde gezogen; verdeckte Pfeile wurden ggf. nachgemessen."""
        self._sync()
        by_id = {d.get("dart_id"): d for d in self.darts if d.get("dart_id") is not None}
        removed = by_id.get(event.get("dart_id"))
        if removed is not None:
            removed["pulled"] = True
            removed["uncertain"] = False
        for result in event.get("remeasured") or []:
            dart = by_id.get(result.get("dart_id"))
            if dart is None or dart.get("source") != "camera":
                continue  # von Hand korrigiert: Hand gewinnt
            try:
                value = make_segment(result.get("number"), result.get("multiplier"))
            except (TypeError, ValueError):
                continue
            dart.update(value)
            dart["uncertain"] = False
            dart["remeasured"] = True
        for dart_id in event.get("unresolved") or []:
            if dart_id in by_id:
                by_id[dart_id]["uncertain"] = False

    def pull_hint(self):
        """Welcher Pfeil soll zuerst gezogen werden? {"check": i, "pull": [j, ...]} (Indizes) oder None."""
        for index, dart in enumerate(self.darts):
            if not dart.get("uncertain") or dart.get("source") != "camera":
                continue
            pull = [i for i, other in enumerate(self.darts)
                    if other.get("dart_id") in dart.get("occluders", []) and not other.get("pulled")]
            return {"check": index, "pull": pull}
        return None

    def handle_takeout(self):
        self._sync()
        if not (self.feature_enabled and self.enabled and self.playable()) or not self.darts:
            return None
        return self.commit()

    # ------------------------------------------------------------ Bedienung

    def set_enabled(self, enabled: bool):
        self.enabled = bool(enabled) and self.feature_enabled
        self._sync()
        self.darts = []
        self.removed = []

    def edit(self, index: int, number, multiplier):
        """Pfeil korrigieren; index == Anzahl Pfeile fügt einen fehlenden Pfeil hinzu."""
        self._sync()
        dart = make_segment(number, multiplier)
        index = int(index)
        if 0 <= index < len(self.darts):
            old = self.darts[index]
            # Bild und ursprüngliche Erkennung behalten: daraus wird beim Eintragen ein Trainings-Label
            self.darts[index] = {**dart, "source": "edited", "record": old.get("record"),
                                 "detected": old.get("detected"), "dart_id": old.get("dart_id"),
                                 "pulled": old.get("pulled", False)}
        elif index == len(self.darts) and len(self.darts) < 3:
            self.darts.append({**dart, "source": "edited", "record": None, "detected": None})
        else:
            raise ValueError("Ungültiger Pfeil.")

    def delete(self, index: int):
        self._sync()
        index = int(index)
        if not 0 <= index < len(self.darts):
            raise ValueError("Ungültiger Pfeil.")
        removed = self.darts.pop(index)
        if removed.get("detected"):
            self.removed.append(removed)

    def clear(self):
        self._sync()
        self.darts = []
        self.removed = []
        self.closed_by_reopen = False

    def commit(self):
        """Trägt die offene Aufnahme über die normale Spiellogik ein."""
        self._sync()
        if not self.playable():
            return None
        _, reason, used, total = self.visit_status()
        darts = list(self.darts[:used]) if reason in ("checkout", "bust") else list(self.darts)

        if self.game.mode == "501":
            state = self.game.update_score(total)
            if self.game.pending_checkout is not None:
                state = self.game.confirm_checkout(max(1, min(3, len(darts))))
        else:
            shots = [self._cricket_shot(d) for d in darts] or [{"target": "miss", "multiplier": 0}]
            state = self.game.update_score({"shots": shots})

        self._write_labels(darts)
        self.last_winner = (state or {}).get("winner")
        self.removed = []
        self.darts = []
        self.closed_by_reopen = False
        self.visit_key = self._key()
        self.last_commit = {"darts": darts, "key": self.visit_key}
        return state

    def _write_labels(self, darts):
        """Eingetragene Aufnahme als Trainingsdaten festhalten: was erkannt wurde und was richtig war."""
        mode = getattr(self.game, "mode", None)
        try:
            for dart in darts:
                detected, record = dart.get("detected"), dart.get("record")
                if detected is None:
                    records.write_label(None, None, dart["label"], "verpasst", mode)
                elif dart["label"] == detected:
                    records.write_label(record, detected, dart["label"], "bestätigt", mode)
                else:
                    records.write_label(record, detected, dart["label"], "korrigiert", mode)
            for dart in self.removed:
                records.write_label(dart.get("record"), dart.get("detected"), "kein Pfeil", "kein Pfeil", mode)
        except Exception as exc:  # Labels dürfen das Spiel nie stören
            print(f"[dartcam] Labels nicht gespeichert: {exc}")

    def reopen(self):
        """Letzte Kamera-Aufnahme zurücknehmen und wieder zum Korrigieren öffnen."""
        if self.last_commit is None or self.last_commit["key"] != self._key() or not self.game.history:
            raise ValueError("Die letzte Aufnahme kann nicht mehr geöffnet werden.")
        state = self.game.go_back()
        self.visit_key = self._key()
        self.darts = list(self.last_commit["darts"])
        self.closed_by_reopen = True
        self.last_commit = None
        self.last_winner = None
        return state

    @staticmethod
    def _cricket_shot(dart):
        if dart["number"] in CRICKET_TARGETS:
            return {"target": str(dart["number"]), "multiplier": dart["multiplier"]}
        if dart["number"] == 25:
            return {"target": "bull", "multiplier": dart["multiplier"]}
        return {"target": "miss", "multiplier": 0}
