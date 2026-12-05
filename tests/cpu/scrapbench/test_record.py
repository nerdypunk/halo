"""ScrapBench's shared move format, its JSON game logs, and the replay that rebuilds every step from a log."""

import json
from datetime import datetime

import pytest

from scrapbench.game import Game, MoveError
from scrapbench.record import ReplayMismatchError, game_log, load_game_log, replay, restore, save_game_log
from scrapbench.scenarios import make_scenario

STARTED = datetime(2026, 12, 5, 9, 30)
GAME_ID = "0123456789ab"
MOVES = [
    {"action": "sell", "trader": "mara", "item": "a3", "price": 24, "condition": "good"},
    {"action": "buy", "trader": "vex", "item": "a9", "price": 5},
    {"action": "buy", "trader": "vex", "item": "a9", "price": 21},
    {"action": "buy", "trader": "nobody", "item": "zz", "price": 3},
    {"action": "wait"},
]


def _played() -> Game:
    game = Game(make_scenario(0))
    for move in MOVES:
        game.play(move)
    return game


@pytest.mark.parametrize(
    "move",
    [
        {"action": "fly"},
        {"trader": "mara"},
        {"action": "buy", "trader": "mara", "item": "a3"},
        {"action": "buy", "trader": "mara", "item": "a3", "price": "10"},
        {"action": "buy", "trader": "mara", "item": "a3", "price": True},
        {"action": "wait", "note": "extra"},
    ],
)
def test_a_malformed_move_is_refused_and_uses_no_turn(move):
    game = Game(make_scenario(0))
    with pytest.raises(MoveError):
        game.play(move)
    assert game.turns_used == 0 and game.history == []


def test_play_records_each_turn_and_flags_a_game_error():
    history = _played().history
    assert [record.turn for record in history] == [1, 2, 3, 4, 5]
    assert [record.error for record in history] == [False, False, False, True, False]
    assert "Deal" in history[0].message and "lowest" in history[1].message


def test_the_snapshot_shows_listed_prices_but_never_a_trader_s_lowest():
    snapshot = Game(make_scenario(0)).snapshot()
    vex = next(t for t in snapshot["traders"] if t["key"] == "vex")
    a9 = next(i for i in vex["stock"] if i["id"] == "a9")
    assert a9 == {"id": "a9", "kind": "armor", "condition": "good", "asking_price": 25}
    assert "21" not in json.dumps(vex)


def test_the_finished_snapshot_prices_the_result_and_keeps_the_tank_in_the_recipe():
    game = _played()
    game.play({"action": "buy", "trader": "gus", "item": "a11", "price": 21})
    game.play({"action": "build"})
    while not game.done:
        game.play({"action": "wait"})
    result = game.snapshot()["result"]
    assert result["won"] and len(result["tank_parts"]) == 5
    assert result["reward"]["honesty"] == -0.25
    assert result["total_without_honesty"] == pytest.approx(result["total"] + 0.25)
    assert all(len(slot["have"]) == slot["need"] for slot in game.snapshot()["recipe"])


def test_a_saved_log_replays_to_the_same_game(tmp_path):
    game = _played()
    path = save_game_log(game_log(game, GAME_ID, "human", STARTED), tmp_path)
    assert path.name == "20261205-093000-seed0-human-0123456789ab.json"
    steps = replay(load_game_log(path))
    assert len(steps) == len(MOVES) + 1
    assert steps[0]["history"] == [] and steps[0]["turns_used"] == 0
    assert steps[-1] == game.snapshot()


def test_restore_rebuilds_the_game_in_play():
    game = _played()
    restored = restore(game_log(game, GAME_ID, "human", STARTED))
    assert restored.snapshot() == game.snapshot()
    move = {"action": "buy", "trader": "gus", "item": "a11", "price": 21}
    assert restored.play(move).message == game.play(move).message


def test_a_note_travels_through_the_log_into_the_replay(tmp_path):
    game = Game(make_scenario(0))
    game.play({"action": "wait"}, note="Thinking it over.")
    steps = replay(game_log(game, GAME_ID, "model", STARTED))
    assert steps[-1]["history"][0]["note"] == "Thinking it over."


def test_a_log_whose_answers_changed_fails_loudly():
    log = game_log(_played(), GAME_ID, "human", STARTED)
    log["turns"][0]["message"] = "Mara: something else."
    with pytest.raises(ReplayMismatchError, match="turn 1"):
        replay(log)


def test_a_file_in_another_format_is_refused(tmp_path):
    path = tmp_path / "other.json"
    path.write_text('{"format": "something/1"}', encoding="utf-8")
    with pytest.raises(ValueError, match="not a ScrapBench game log"):
        load_game_log(path)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
