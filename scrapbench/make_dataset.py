"""The ScrapBench dataset: one row per scenario seed, with `train` and `test` splits drawn from disjoint seed ranges.
A row's `prompt` is the game's opening view; the environment rebuilds the game from its `seed`."""

import argparse
import sys
from pathlib import Path
from typing import Any

from datasets import Dataset, DatasetDict

from scrapbench.game import Game
from scrapbench.scenarios import make_scenario, split_seeds


def dataset_rows(split: str, count: int) -> list[dict[str, Any]]:
    return [{"prompt": Game(make_scenario(seed)).observation(), "seed": seed} for seed in split_seeds(split, count)]


def build_dataset(train_size: int, test_size: int) -> DatasetDict:
    return DatasetDict(
        {
            "train": Dataset.from_list(dataset_rows("train", train_size)),
            "test": Dataset.from_list(dataset_rows("test", test_size)),
        }
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-size", type=int, default=2000, help="training scenarios (seeds 0 and up)")
    parser.add_argument("--test-size", type=int, default=100, help="held-out scenarios (seeds 1,000,000 and up)")
    parser.add_argument("--out", type=Path, default=Path("data/scrapbench-seeds"), help="where the dataset is saved")
    args = parser.parse_args()
    build_dataset(args.train_size, args.test_size).save_to_disk(str(args.out))
    sys.stdout.write(f"Saved {args.train_size} train and {args.test_size} test scenarios to {args.out}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
