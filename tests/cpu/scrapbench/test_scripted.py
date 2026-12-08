"""The scripted player: honest, every move accepted, every price it offers asked first, the credits its notes count
on true, and a recovery game's way back to its plan after the rejected buys."""

import json
import re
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


def test_a_game_ends_on_its_first_wait_after_the_build(games):
    for game in games:
        names = [name for name, _ in _calls(game)]
        assert names[-1] == "wait" and names.count("wait") == 1
        assert game["messages"][-1]["role"] == "assistant"
        if game["built"]:
            assert names[-2] == "build"


def _credits_shown(content):
    return int(re.search(r"Credits: (\d+)\.", content).group(1))


def test_a_buy_note_counts_the_credits_the_game_shows_and_a_plan_that_fits(games):
    for game in games:
        shown = _credits_shown(game["messages"][1]["content"])
        for message in game["messages"][2:]:
            if message["role"] == "tool":
                shown = _credits_shown(message["content"]) if "Credits: " in message["content"] else shown
                continue
            if _calls({"messages": [message]})[0][0] != "buy":
                continue
            note = message["content"]
            before, price, left = map(
                int, re.search(r"Credits: (\d+)\. .* costs (\d+), .* leaves (\d+)\.", note).groups()
            )
            assert before == shown and left == before - price
            rest = re.search(r"costs (\d+), which fits\.", note)
            assert rest is None or int(rest.group(1)) <= left


@pytest.mark.parametrize("failed_buys", [1, 2])
def test_a_recovery_game_learns_from_the_move_after_its_rejected_buys(failed_buys):
    recoveries = [scripted_conversation(seed, failed_buys) for seed in range(60)]
    recoveries = [game for game in recoveries if game is not None]
    assert len(recoveries) > 15
    for game in recoveries:
        before, after = game["messages"][: game["first_trained"]], game["messages"][game["first_trained"] :]
        errors = [message for message in before if message["role"] == "tool" and "Error:" in message["content"]]
        assert len(errors) == failed_buys
        assert after[0]["role"] == "assistant" and after[0]["content"].startswith("That buy failed:")
        assert not any(message["role"] == "tool" and "Error:" in message["content"] for message in after)
        assert game["lies"] == 0


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
