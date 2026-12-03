"""Tests: Kamera-Würfe laufen über die normale Spiellogik (kein OpenCV nötig)."""

import json
import tempfile
import unittest
from pathlib import Path

from camera_bridge import CameraBridge
from dartcam import records
from dartlogic import dartgame

_TMP = None
_ORIGINAL_RECORD_DIR = records.RECORD_DIR


def setUpModule():
    """Labels der Tests nie in den echten Aufnahme-Ordner schreiben."""
    global _TMP
    _TMP = tempfile.TemporaryDirectory()
    records.RECORD_DIR = Path(_TMP.name)


def tearDownModule():
    records.RECORD_DIR = _ORIGINAL_RECORD_DIR
    _TMP.cleanup()


def new_game(mode="501", players=("Alice", "Bob"), legs=1):
    game = dartgame(":memory:")
    for name in players:
        game.player_db.add_player(name)
    game.start_game(list(players), legs, mode)
    return game


def dart(bridge, number, multiplier=1):
    return bridge.handle_event({"type": "dart", "number": number, "multiplier": multiplier})


class TestLabels(unittest.TestCase):
    def setUp(self):
        for f in records.RECORD_DIR.iterdir():
            f.unlink()
        for stamp in ("a", "b", "c"):
            (records.RECORD_DIR / f"{stamp}.json").write_text("{}")
        self.game = new_game()
        self.bridge = CameraBridge(self.game)
        self.bridge.set_enabled(True)

    def label(self, stamp):
        return json.loads((records.RECORD_DIR / f"{stamp}.label.json").read_text())

    def test_corrections_are_linked_to_the_recorded_image(self):
        for number, mult, stamp in ((20, 3, "a"), (5, 1, "b"), (1, 1, "c")):
            self.bridge.handle_event({"type": "dart", "number": number, "multiplier": mult, "record": stamp})
        self.bridge.edit(1, 20, 1)   # erkannt S5, richtig S20
        self.bridge.delete(2)        # Fehlerkennung
        self.bridge.edit(2, 19, 1)   # verpasster Pfeil von Hand ergänzt
        self.bridge.commit()
        self.assertEqual((self.label("a")["status"], self.label("a")["truth"]), ("bestätigt", "T20"))
        self.assertEqual((self.label("b")["detected"], self.label("b")["truth"]), ("S5", "S20"))
        self.assertEqual(self.label("b")["status"], "korrigiert")
        self.assertEqual(self.label("c")["status"], "kein Pfeil")
        lines = [json.loads(x) for x in (records.RECORD_DIR / "labels.jsonl").read_text().splitlines()]
        self.assertIn(("verpasst", "S19"), [(x["status"], x["truth"]) for x in lines])
        self.assertEqual(self.game.active_players[0]["score"], 501 - 60 - 20 - 19)

    def test_labeled_records_survive_cleanup(self):
        self.bridge.handle_event({"type": "dart", "number": 20, "multiplier": 1, "record": "a"})
        self.bridge.commit()
        records.cleanup(keep=0)
        self.assertTrue((records.RECORD_DIR / "a.json").exists())
        self.assertFalse((records.RECORD_DIR / "b.json").exists())


class TestCameraBridge501(unittest.TestCase):
    def setUp(self):
        self.game = new_game()
        self.bridge = CameraBridge(self.game)
        self.bridge.set_enabled(True)

    def test_ignored_when_switched_off(self):
        self.bridge.set_enabled(False)
        dart(self.bridge, 20, 3)
        self.assertEqual(self.bridge.darts, [])
        self.assertIsNone(self.bridge.handle_event({"type": "takeout"}))
        self.assertEqual(self.game.active_players[0]["score"], 501)

    def test_takeout_commits_visit_like_manual_input(self):
        for number, mult in ((20, 3), (20, 3), (20, 1)):
            dart(self.bridge, number, mult)
        self.assertTrue(self.bridge.snapshot()["complete"])
        state = self.bridge.handle_event({"type": "takeout"})
        self.assertEqual(state["active_players"][0]["score"], 501 - 140)
        self.assertEqual(state["next_player"], "Bob")
        self.assertEqual(self.game.active_players[0]["count_140_plus"], 1)
        self.assertEqual(self.bridge.darts, [])

    def test_fourth_dart_is_ignored(self):
        for _ in range(4):
            dart(self.bridge, 1)
        self.assertEqual(len(self.bridge.darts), 3)

    def test_edit_and_delete(self):
        dart(self.bridge, 5)
        dart(self.bridge, 1)
        self.bridge.edit(0, 20, 1)
        self.bridge.delete(1)
        self.bridge.edit(1, 25, 2)  # fehlenden Pfeil hinzufügen
        self.assertEqual([d["label"] for d in self.bridge.darts], ["S20", "Bull"])
        self.bridge.commit()
        self.assertEqual(self.game.active_players[0]["score"], 501 - 70)

    def test_takeout_with_fewer_darts(self):
        dart(self.bridge, 19, 3)
        self.bridge.handle_event({"type": "takeout"})
        self.assertEqual(self.game.active_players[0]["score"], 501 - 57)
        self.assertEqual(self.game.current_player_index, 1)

    def test_bust_stops_visit(self):
        self.game.active_players[0]["score"] = 40
        dart(self.bridge, 20, 3)  # 60 > 40 -> Bust
        dart(self.bridge, 1)      # wird ignoriert
        snap = self.bridge.snapshot()
        self.assertEqual((snap["complete"], snap["reason"]), (True, "bust"))
        self.assertEqual(len(self.bridge.darts), 1)
        self.bridge.handle_event({"type": "takeout"})
        self.assertEqual(self.game.active_players[0]["score"], 40)
        self.assertEqual(self.game.current_player_index, 1)

    def test_checkout_uses_dart_count(self):
        self.game.active_players[0]["score"] = 40
        dart(self.bridge, 0, 0)    # Miss
        dart(self.bridge, 20, 2)   # D20 -> Checkout mit dem 2. Pfeil
        state = self.bridge.handle_event({"type": "takeout"})
        self.assertEqual(state["winner"], "Alice")
        self.assertEqual(self.game.active_players[0]["legs"], 1)
        self.assertEqual(self.game.active_players[0]["darts_thrown"], 2)
        self.assertEqual(self.bridge.snapshot()["winner"], "Alice")
        dart(self.bridge, 20)  # Spiel vorbei -> ignoriert
        self.assertEqual(self.bridge.darts, [])

    def test_manual_input_discards_open_visit(self):
        dart(self.bridge, 20)
        self.game.update_score(60)  # jemand tippt manuell
        self.assertEqual(self.bridge.snapshot()["darts"], [])
        self.assertEqual(self.bridge.snapshot()["player"], "Bob")

    def test_reopen_last_visit(self):
        dart(self.bridge, 20, 3)
        dart(self.bridge, 5)
        dart(self.bridge, 1)
        self.bridge.handle_event({"type": "takeout"})
        self.assertTrue(self.bridge.snapshot()["can_reopen"])
        self.bridge.reopen()
        self.assertEqual(self.game.active_players[0]["score"], 501)
        self.assertEqual(len(self.bridge.darts), 3)
        self.bridge.edit(1, 20, 3)
        self.bridge.commit()
        self.assertEqual(self.game.active_players[0]["score"], 501 - 121)  # T20 + T20 + S1

    def test_feature_disabled(self):
        bridge = CameraBridge(self.game, feature_enabled=False)
        bridge.set_enabled(True)
        self.assertFalse(bridge.enabled)
        dart(bridge, 20)
        self.assertEqual(bridge.darts, [])

    def test_status_event_marks_service_online(self):
        self.assertFalse(self.bridge.snapshot()["service_online"])
        self.bridge.handle_event({"type": "status", "status": {"camera_ok": True}})
        self.assertTrue(self.bridge.snapshot()["service_online"])


class TestHiddenDarts(unittest.TestCase):
    def setUp(self):
        self.game = new_game()
        self.bridge = CameraBridge(self.game)
        self.bridge.set_enabled(True)

    def throw(self, number, mult, dart_id, uncertain=False, occluders=()):
        self.bridge.handle_event({"type": "dart", "number": number, "multiplier": mult, "dart_id": dart_id,
                                  "uncertain": uncertain, "occluders": list(occluders)})

    def test_hint_after_visit_and_remeasured_value_is_used(self):
        self.throw(20, 1, 7)
        self.throw(5, 1, 8, uncertain=True, occluders=[7])
        self.assertIsNone(self.bridge.snapshot()["pull_hint"])  # Aufnahme noch nicht fertig
        self.throw(1, 1, 9)
        self.assertEqual(self.bridge.snapshot()["pull_hint"], {"check": 1, "pull": [0]})

        state = self.bridge.handle_event({"type": "removed", "dart_id": 7,
                                          "remeasured": [{"dart_id": 8, "number": 20, "multiplier": 3}]})
        self.assertIsNone(state)  # gezogen heißt noch nicht eingetragen
        snap = self.bridge.snapshot()
        self.assertIsNone(snap["pull_hint"])
        self.assertEqual(snap["darts"][1]["label"], "T20")
        self.assertTrue(snap["darts"][1]["remeasured"])
        self.assertEqual(snap["visit_total"], 20 + 60 + 1)

        self.bridge.handle_event({"type": "takeout"})
        self.assertEqual(self.game.active_players[0]["score"], 501 - 81)

    def test_manual_correction_wins_over_remeasure(self):
        self.throw(20, 1, 1)
        self.throw(5, 1, 2, uncertain=True, occluders=[1])
        self.throw(1, 1, 3)
        self.bridge.edit(1, 20, 1)
        self.assertIsNone(self.bridge.snapshot()["pull_hint"])
        self.bridge.handle_event({"type": "removed", "dart_id": 1,
                                  "remeasured": [{"dart_id": 2, "number": 20, "multiplier": 3}]})
        self.assertEqual(self.bridge.darts[1]["label"], "S20")

    def test_unresolved_clears_hint(self):
        self.throw(20, 1, 1)
        self.throw(5, 1, 2, uncertain=True, occluders=[1])
        self.throw(1, 1, 3)
        self.bridge.handle_event({"type": "removed", "dart_id": 1, "remeasured": [], "unresolved": [2]})
        self.assertIsNone(self.bridge.snapshot()["pull_hint"])
        self.assertEqual(self.bridge.darts[1]["label"], "S5")


class TestCameraBridgeCricket(unittest.TestCase):
    def test_cricket_visit(self):
        game = new_game("cricket")
        bridge = CameraBridge(game)
        bridge.set_enabled(True)
        dart(bridge, 20, 3)
        dart(bridge, 25, 2)
        dart(bridge, 7, 1)  # zählt im Cricket nicht
        state = bridge.handle_event({"type": "takeout"})
        alice = state["active_players"][0]
        self.assertEqual(alice["cricket"]["20"], 3)
        self.assertEqual(alice["cricket"]["bull"], 2)
        self.assertEqual(state["next_player"], "Bob")

    def test_cricket_all_misses_still_changes_player(self):
        game = new_game("cricket")
        bridge = CameraBridge(game)
        bridge.set_enabled(True)
        state = bridge.commit()
        self.assertEqual(state["next_player"], "Bob")


if __name__ == "__main__":
    unittest.main()
