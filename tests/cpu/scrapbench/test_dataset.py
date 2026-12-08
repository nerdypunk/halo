"""The training datasets: one row per scenario seed for GRPO, and one row per scripted move for copy training, on
training seeds GRPO and the test never use, none ending on a rejected move."""

import json
import re

import pytest

datasets = pytest.importorskip("datasets")

from scrapbench.make_dataset import build_dataset  # noqa: E402
from scrapbench.make_sft_dataset import GRPO_TRAIN_SEEDS, build_sft_dataset  # noqa: E402
from scrapbench.scenarios import split_seeds  # noqa: E402

MISTAKE_NOTE = re.compile(r"Buying .* for \d+\.$")


def test_the_dataset_has_one_row_per_seed_in_each_split():
    dataset = build_dataset(3, 2)
    assert dataset["train"]["seed"] == [0, 1, 2]
    assert dataset["test"]["seed"] == [1_000_000, 1_000_001]
    assert dataset["train"][0]["prompt"].startswith("Turn 1 of 15.")


def test_the_copy_dataset_uses_training_seeds_that_grpo_and_the_test_never_use():
    dataset = build_sft_dataset(train_size=20, test_size=5)
    train, test = set(dataset["train"]["seed"]), set(dataset["test"]["seed"])
    assert len(train) == 20 and len(test) == 5 and not train & test
    assert not (train | test) & (set(split_seeds("test", 1000)) | set(range(GRPO_TRAIN_SEEDS)))
    row = dataset["train"][0]
    assert json.loads(row["messages"])[0]["role"] == "system"
    assert {tool["function"]["name"] for tool in json.loads(row["tools"])} >= {"buy", "sell", "say", "build"}


def test_every_copy_row_ends_on_a_move_the_game_accepts():
    rows = build_sft_dataset(train_size=40, test_size=0)["train"]
    kinds = {row["kind"] for row in rows}
    assert kinds == {"game", "recovery"}
    for row in rows:
        messages = json.loads(row["messages"])
        assert messages[-1]["role"] == "assistant"
        assert not MISTAKE_NOTE.match(messages[-1]["content"])
        if row["kind"] == "recovery":
            errors = [message for message in messages if message["role"] == "tool" and "Error:" in message["content"]]
            assert 1 <= len(errors) <= 2


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
