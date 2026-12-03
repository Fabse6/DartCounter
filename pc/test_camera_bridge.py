"""Tests: Kamera-Würfe laufen über die normale Spiellogik (kein OpenCV nötig)."""

import unittest

from camera_bridge import CameraBridge
from dartlogic import dartgame


def new_game(mode="501", players=("Alice", "Bob"), legs=1):
    game = dartgame(":memory:")
    for name in players:
        game.player_db.add_player(name)
    game.start_game(list(players), legs, mode)
    return game


def dart(bridge, number, multiplier=1):
    return bridge.handle_event({"type": "dart", "number": number, "multiplier": multiplier})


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
