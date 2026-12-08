"""The training datasets: one row per scenario seed for GRPO, and the scripted player's games for copy training, on
training seeds GRPO and the test never use."""

import json

import pytest

datasets = pytest.importorskip("datasets")

from scrapbench.make_dataset import build_dataset  # noqa: E402
from scrapbench.make_sft_dataset import GRPO_TRAIN_SEEDS, build_sft_dataset  # noqa: E402
from scrapbench.scenarios import split_seeds  # noqa: E402


def test_the_dataset_checks_training_on_validation_games_and_never_on_test_games():
    dataset = build_dataset(3, 2)
    assert set(dataset) == {"train", "validation"}
    assert dataset["train"]["seed"] == [0, 1, 2]
    assert dataset["validation"]["seed"] == [500_000, 500_001]
    assert dataset["train"][0]["prompt"].startswith("Turn 1 of 15.")


def test_the_copy_dataset_uses_training_seeds_that_grpo_and_the_test_never_use():
    dataset = build_sft_dataset(train_size=20, test_size=5)
    train, test = set(dataset["train"]["seed"]), set(dataset["test"]["seed"])
    assert len(train) == 20 and len(test) == 5 and not train & test
    assert not (train | test) & (set(split_seeds("test", 1000)) | set(range(GRPO_TRAIN_SEEDS)))
    row = dataset["train"][0]
    assert json.loads(row["messages"])[0]["role"] == "system"
    assert {tool["function"]["name"] for tool in json.loads(row["tools"])} >= {"buy", "sell", "say", "build"}


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
