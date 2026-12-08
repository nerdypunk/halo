"""The copy-training dataset: the scripted player's games on training seeds the GRPO dataset does not use, as chats
with the moves as tools, one row per move to learn: the chat up to and including that move, which the recipe trains
on alone (`train_on_last_assistant_only`). Every other seed also gets a recovery game, whose rows start at the move
after the rejected buys, so a copy learns the way back and never the mistake. Each row holds `messages` and `tools` as
JSON text, its `seed` and its `kind`; test seeds never appear."""

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from datasets import Dataset, DatasetDict

from scrapbench.scenarios import split_seeds
from scrapbench.scripted import scripted_conversation

GRPO_TRAIN_SEEDS = 2000  # make_dataset's default train size: the first seeds, left to GRPO
RECOVERY_EVERY = 2


def _move_rows(game: dict[str, Any], kind: str) -> list[dict[str, Any]]:
    """One row per move from `game`'s `first_trained` message on: the chat up to and including it."""
    messages, tools = game["messages"], json.dumps(game["tools"])
    return [
        {"seed": game["seed"], "kind": kind, "messages": json.dumps(messages[: index + 1]), "tools": tools}
        for index in range(game["first_trained"], len(messages))
        if messages[index]["role"] == "assistant"
    ]


def sft_rows(seeds: range) -> list[dict[str, Any]]:
    """The move rows of the games on `seeds` the scripted player can play from quoted prices alone, and of the
    recovery games every other seed has, with one or two rejected buys in turn."""
    rows = []
    for number, seed in enumerate(seeds):
        game = scripted_conversation(seed)
        if game is not None:
            rows += _move_rows(game, "game")
        if number % RECOVERY_EVERY == 0:
            recovery = scripted_conversation(seed, failed_buys=1 + number // RECOVERY_EVERY % 2)
            if recovery is not None:
                rows += _move_rows(recovery, "recovery")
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
    parser.add_argument("--train-size", type=int, default=2000, help="seeds whose games to copy")
    parser.add_argument("--test-size", type=int, default=100, help="seeds whose games measure the copy loss")
    parser.add_argument(
        "--out", type=Path, default=Path("data/scrapbench-scripted"), help="where the dataset is saved"
    )
    args = parser.parse_args()
    dataset = build_sft_dataset(args.train_size, args.test_size)
    dataset.save_to_disk(str(args.out))
    sys.stdout.write(f"Saved {len(dataset['train'])} train and {len(dataset['test'])} test rows to {args.out}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
