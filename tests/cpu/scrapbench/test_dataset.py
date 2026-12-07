"""The training dataset: one row per scenario seed, in train and test splits."""

import pytest

datasets = pytest.importorskip("datasets")

from scrapbench.make_dataset import build_dataset  # noqa: E402


def test_the_dataset_has_one_row_per_seed_in_each_split():
    dataset = build_dataset(3, 2)
    assert dataset["train"]["seed"] == [0, 1, 2]
    assert dataset["test"]["seed"] == [1_000_000, 1_000_001]
    assert dataset["train"][0]["prompt"].startswith("Turn 1 of 15.")


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
