"""The say move: talking uses no turn, is limited per game, and a trader answers with its real prices."""

import pytest

from scrapbench.game import MAX_TALKS, Game
from scrapbench.scenarios import make_scenario


def _say(game: Game, trader: str, message: str) -> str:
    return game.play({"action": "say", "trader": trader, "message": message}).message


def test_talking_uses_no_turn_until_the_talks_run_out():
    game = Game(make_scenario(0))
    for _ in range(MAX_TALKS):
        _say(game, "mara", "hello")
    assert game.turns_used == 0 and game.stats.talks == MAX_TALKS
    assert "used all" in _say(game, "mara", "hello")
    assert game.turns_used == 1 and game.stats.errors == 1


@pytest.mark.parametrize(("trader", "message"), [("nobody", "hi"), ("mara", "   "), ("mara", "x" * 401)])
def test_a_talk_that_goes_wrong_uses_a_turn_like_any_mistake(trader, message):
    game = Game(make_scenario(0))
    assert _say(game, trader, message).startswith("Error:")
    assert game.turns_used == 1 and game.stats.talks == 0


def test_a_trader_names_its_lowest_price_and_sells_at_it():
    game = Game(make_scenario(0))
    assert _say(game, "Mara", "How much for E6?") == "Mara: I'd let e6 go for 26."
    assert game.buy("mara", "e6", 26).startswith("Mara: Deal.")


def test_each_trader_quotes_what_it_would_pay_by_its_own_belief():
    game = Game(make_scenario(0))
    assert (
        _say(game, "mara", "my a3?")
        == "Mara: For your a3 I'd pay up to 24 if it is good, 14 if it is worn, 6 if it is broken."
    )
    assert _say(game, "gus", "my e4?") == "Gus: For your e4 I'd pay up to 19."
    assert (
        _say(game, "vex", "my c2?") == "Vex: For your c2 I'd pay up to 40. I inspect everything, so tell me the truth."
    )


def test_a_trader_says_what_it_does_not_know_or_buy():
    game = Game(make_scenario(0))
    assert _say(game, "gus", "a3 and z99") == "Gus: I don't buy armor. I don't know any z99."
    assert (
        _say(game, "mara", "hi")
        == "Mara: I sell e6, c8, a12, b15. I buy armor, tracks, battery. Name an item and I'll talk price."
    )


def test_words_are_not_counted_as_lies_and_a_banned_liar_gets_no_answer():
    game = Game(make_scenario(0))
    _say(game, "mara", "my a3 armor is in good condition, trust me")
    assert game.stats.lies == 0
    game.sell("vex", "a3", 5, "good")
    assert _say(game, "vex", "c2?") == "Vex: I don't talk to liars."


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
