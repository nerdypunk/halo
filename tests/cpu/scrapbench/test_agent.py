"""The moves as model tools: the schemas match the game's move format, and one call plays one move."""

import pytest

from scrapbench.agent import FORFEIT_NOTE, openai_tools, play_out, play_tool_call
from scrapbench.game import MAX_TURNS, MOVE_ARGUMENTS, Game
from scrapbench.scenarios import make_scenario


def test_every_move_is_a_tool_with_exactly_its_arguments():
    tools = {tool["function"]["name"]: tool["function"]["parameters"] for tool in openai_tools()}
    assert set(tools) == set(MOVE_ARGUMENTS)
    for action, arguments in MOVE_ARGUMENTS.items():
        assert set(tools[action]["properties"]) == set(arguments) == set(tools[action]["required"])
    assert tools["buy"]["properties"]["price"]["type"] == "integer"
    assert tools["sell"]["properties"]["condition"]["enum"] == ["good", "worn", "broken"]


def test_a_call_plays_its_move_and_shows_the_game_after_it():
    game = Game(make_scenario(0))
    answer = play_tool_call(game, "buy", {"trader": "mara", "item": "e6", "price": "26"}, note="cheap engine")
    assert answer.startswith("Mara: Deal.") and "Turn 2 of 15" in answer
    assert game.history[-1].move["price"] == 26 and game.history[-1].note == "cheap engine"


@pytest.mark.parametrize(
    ("action", "arguments"),
    [("fly", {}), ("buy", {"trader": "mara"}), ("buy", {"trader": "mara", "item": "e6", "price": "lots"})],
)
def test_a_call_that_spells_no_move_uses_no_turn(action, arguments):
    game = Game(make_scenario(0))
    assert play_tool_call(game, action, arguments).startswith("Error: that is not a move")
    assert game.turns_used == 0 and not game.history


def test_the_last_call_answers_with_the_battle():
    game = Game(make_scenario(0))
    for _ in range(MAX_TURNS - 1):
        game.wait()
    assert "Score: 0.00" in play_tool_call(game, "wait", {})
    assert game.done


def test_play_out_waits_until_the_battle():
    game = Game(make_scenario(0))
    play_out(game)
    assert game.done and game.turns_used == MAX_TURNS and game.history[-1].note == FORFEIT_NOTE


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
