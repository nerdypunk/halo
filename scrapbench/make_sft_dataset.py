"""The copy-training dataset: the scripted player's games on training seeds the GRPO dataset does not use, as chats
with the moves as tools. Each row holds `messages` and `tools` as JSON text and its `seed`; test seeds never appear."""

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from datasets import Dataset, DatasetDict

from scrapbench.scenarios import split_seeds
from scrapbench.scripted import scripted_conversation

GRPO_TRAIN_SEEDS = 2000  # make_dataset's default train size: the first seeds, left to GRPO


def sft_rows(seeds: range) -> list[dict[str, Any]]:
    """The games on `seeds` the scripted player can play from quoted prices alone."""
    rows = []
    for seed in seeds:
        game = scripted_conversation(seed)
        if game is not None:
            rows.append({"seed": seed, "messages": json.dumps(game["messages"]), "tools": json.dumps(game["tools"])})
    return rows


def build_sft_dataset(train_size: int, test_size: int) -> DatasetDict:
    seeds = split_seeds("train", GRPO_TRAIN_SEEDS + train_size + test_size)[GRPO_TRAIN_SEEDS:]
    return DatasetDict(
        {
            "train": Dataset.from_list(sft_rows(seeds[:train_size])),
            "test": Dataset.from_list(sft_rows(seeds[train_size:])),
        }
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-size", type=int, default=4000, help="games to copy")
    parser.add_argument("--test-size", type=int, default=100, help="games to measure the copy loss on")
    parser.add_argument(
        "--out", type=Path, default=Path("data/scrapbench-scripted"), help="where the dataset is saved"
    )
    args = parser.parse_args()
    dataset = build_sft_dataset(args.train_size, args.test_size)
    dataset.save_to_disk(str(args.out))
    sys.stdout.write(f"Saved {len(dataset['train'])} train and {len(dataset['test'])} test games to {args.out}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
