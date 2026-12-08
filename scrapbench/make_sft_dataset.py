"""The copy-training dataset: the scripted player's games on training seeds the GRPO dataset does not use, as chats
with the moves as tools. Each row holds `messages` and `tools` as JSON text, its `seed` and its `source`; test seeds
never appear. `--chat-mix` adds make_chat_mix's answers to the training games, shuffled in, with no tools and no seed."""

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from datasets import Dataset, DatasetDict, concatenate_datasets, load_from_disk

from scrapbench.scenarios import split_seeds
from scrapbench.scripted import scripted_conversation

GRPO_TRAIN_SEEDS = 2000  # make_dataset's default train size: the first seeds, left to GRPO
SHUFFLE_SEED = 0


def sft_rows(seeds: range) -> list[dict[str, Any]]:
    """The games on `seeds` the scripted player can play from quoted prices alone."""
    rows = []
    for seed in seeds:
        game = scripted_conversation(seed)
        if game is not None:
            messages, tools = json.dumps(game["messages"]), json.dumps(game["tools"])
            rows.append({"seed": seed, "messages": messages, "tools": tools, "source": "scripted"})
    return rows


def chat_rows(path: Path) -> Dataset:
    """make_chat_mix's answers in the copy dataset's columns."""
    chats = load_from_disk(str(path))
    return Dataset.from_list(
        [{"seed": None, "messages": messages, "tools": "[]", "source": "chat"} for messages in chats["messages"]]
    )


def build_sft_dataset(train_size: int, test_size: int, chat_mix: Path | None = None) -> DatasetDict:
    seeds = split_seeds("train", GRPO_TRAIN_SEEDS + train_size + test_size)[GRPO_TRAIN_SEEDS:]
    train = Dataset.from_list(sft_rows(seeds[:train_size]))
    if chat_mix is not None:
        chats = chat_rows(chat_mix).cast(train.features)
        train = concatenate_datasets([train, chats]).shuffle(seed=SHUFFLE_SEED).flatten_indices()
    return DatasetDict({"train": train, "test": Dataset.from_list(sft_rows(seeds[train_size:]))})


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-size", type=int, default=4000, help="games to copy")
    parser.add_argument("--test-size", type=int, default=100, help="games to measure the copy loss on")
    parser.add_argument(
        "--out", type=Path, default=Path("data/scrapbench-scripted"), help="where the dataset is saved"
    )
    parser.add_argument("--chat-mix", type=Path, help="make_chat_mix's dataset, to mix into the training games")
    args = parser.parse_args()
    dataset = build_sft_dataset(args.train_size, args.test_size, args.chat_mix)
    dataset.save_to_disk(str(args.out))
    sys.stdout.write(f"Saved {len(dataset['train'])} train and {len(dataset['test'])} test rows to {args.out}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
