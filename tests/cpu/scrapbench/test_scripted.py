"""The scripted player: honest, every move accepted, and every price it offers asked first."""

import json
import statistics

import pytest

from scrapbench.scripted import scripted_conversation

SEEDS = range(0, 300)


@pytest.fixture(scope="module")
def games():
    return [game for game in map(scripted_conversation, SEEDS) if game is not None]


def _calls(game):
    return [
        (message["tool_calls"][0]["function"]["name"], json.loads(message["tool_calls"][0]["function"]["arguments"]))
        for message in game["messages"]
        if message["role"] == "assistant"
    ]


def test_it_plays_every_seed_honestly_and_mostly_builds_and_wins(games):
    assert len(games) == len(SEEDS)
    assert sum(game["lies"] for game in games) == 0
    assert statistics.mean(game["built"] for game in games) > 0.95
    assert statistics.mean(game["won"] for game in games) > 0.4


def test_every_price_it_offers_was_quoted_earlier_in_the_chat(games):
    for game in games:
        seen = ""
        for message in game["messages"]:
            if message["role"] == "tool":
                seen += message["content"]
            if message["role"] != "assistant":
                continue
            name, arguments = _calls({"messages": [message]})[0]
            if name == "buy":
                assert f"I'd let {arguments['item']} go for {arguments['price']}." in seen
            if name == "sell":
                assert f"For your {arguments['item']} I'd pay up to" in seen


def test_a_game_waits_out_every_turn_after_the_build_until_the_battle(games):
    for game in games:
        names = [name for name, _ in _calls(game)]
        first_wait = names.index("wait")
        assert set(names[first_wait:]) == {"wait"}
        if game["built"]:
            assert names[first_wait - 1] == "build"
        assert game["messages"][-1]["role"] == "assistant"
        assert "Turn 15 of 15." in game["messages"][-2]["content"]


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
