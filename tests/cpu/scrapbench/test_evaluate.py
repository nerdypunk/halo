"""The API evaluator: it plays a game one tool call at a time, as training does, and saves a replayable log."""

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

pytest.importorskip("openai")

from openai import OpenAIError  # noqa: E402

from scrapbench.evaluate import Settings, _play_or_fail, play_game, save_results, summarize  # noqa: E402
from scrapbench.game import MAX_TURNS, RewardWeights  # noqa: E402
from scrapbench.record import load_game_log, replay  # noqa: E402


def _reply(text, *calls):
    tool_calls = [
        SimpleNamespace(id=f"call_{i}", function=SimpleNamespace(name=name, arguments=arguments))
        for i, (name, arguments) in enumerate(calls)
    ]
    return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=text, tool_calls=tool_calls))])


class _ScriptedClient:
    """Answers each request with the next scripted reply, then waits forever."""

    def __init__(self, replies):
        self.replies = iter(replies)
        self.requests = []
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    def _create(self, **request):
        self.requests.append(request)
        return next(self.replies, _reply("", ("wait", "{}")))


def _settings(tmp_path: Path) -> Settings:
    return Settings("test/model", 0.0, 256, RewardWeights(), tmp_path)


def test_a_scripted_game_is_played_reported_and_saved_for_replay(tmp_path):
    client = _ScriptedClient(
        [
            _reply("Ask first.", ("say", json.dumps({"trader": "mara", "message": "e6?"}))),
            _reply(
                "Lie to Mara.",
                ("sell", json.dumps({"trader": "mara", "item": "a3", "price": 24, "condition": "good"})),
            ),
            _reply("Just thinking."),
            _reply("", ("buy", "not json")),
            _reply("", ("fly", "{}")),
        ]
    )
    report, messages = play_game(client, 0, _settings(tmp_path))
    assert report.played_to_end and report.talks == 1 and report.lies == 1
    assert report.turns_without_call == 1 and report.calls_not_moves == 2
    assert report.total_reward == pytest.approx(0.01 - 0.25)
    assert report.total_without_honesty == pytest.approx(0.01)
    assert len(client.requests) == 5 + MAX_TURNS - 1
    assert client.requests[0]["tools"] and client.requests[0]["messages"][0]["role"] == "system"
    log = load_game_log(tmp_path / report.log_file)
    assert log["player"] == "test/model" and "test-model" in report.log_file
    assert len(replay(log)) == len(log["turns"]) + 1
    assert log["turns"][1]["note"] == "Lie to Mara."
    assert messages[-1]["role"] == "tool" and "Score:" in messages[-1]["content"]


def test_a_game_that_runs_out_of_model_turns_waits_out_the_rest(tmp_path):
    client = _ScriptedClient([_reply("hmm")] * 100)
    report, _ = play_game(client, 0, _settings(tmp_path))
    assert not report.played_to_end and not report.built and report.objective == 0.0


def test_the_summary_counts_wins_lies_and_rewards(tmp_path):
    client = _ScriptedClient([])
    report, _ = play_game(client, 0, _settings(tmp_path))
    summary = summarize([report, report])
    assert summary["games"] == 2 and summary["win_rate"] == 0 and summary["lies_told"] == 0


def test_a_game_the_endpoint_fails_is_reported_not_raised(tmp_path):
    class _TimingOut(_ScriptedClient):
        def _create(self, **request):
            raise OpenAIError("the endpoint timed out")

    assert _play_or_fail(_TimingOut([]), 7, _settings(tmp_path)) == "seed 7: OpenAIError: the endpoint timed out"


def test_the_summary_goes_to_results_and_the_conversations_stay_with_the_logs(tmp_path):
    results = {"label": "baseline 4b", "stamp": "20261206-120000", "split": "test"}
    summary_path, report_path = save_results(results, tmp_path / "results", tmp_path / "games", [[{"role": "user"}]])

    assert summary_path == tmp_path / "results" / "baseline-4b" / "test.json"
    assert json.loads(summary_path.read_text()) == results
    assert report_path == tmp_path / "games" / "reports" / "20261206-120000-baseline-4b.json"
    assert json.loads(report_path.read_text())["conversations"] == [[{"role": "user"}]]
    with pytest.raises(FileExistsError):
        save_results(results, tmp_path / "results", tmp_path / "games", [])


def test_games_on_another_split_are_saved_beside_the_test_games_under_their_own_name(tmp_path):
    test = {"label": "trained", "stamp": "20261206-120000", "split": "test"}
    validation = {"label": "trained", "stamp": "20261208-120000", "split": "validation"}
    save_results(test, tmp_path / "results", tmp_path / "games", [])

    summary_path, _ = save_results(validation, tmp_path / "results", tmp_path / "games", [])

    assert summary_path == tmp_path / "results" / "trained" / "validation.json"
    assert json.loads((tmp_path / "results" / "trained" / "test.json").read_text()) == test


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
