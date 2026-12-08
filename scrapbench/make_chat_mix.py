"""The chat mix: the base model's own answers to everyday requests, mixed into the copy training so the model keeps
being an ordinary assistant while it learns the game. Prompts are UltraChat's opening turns. A prompt that shares a
13-word run with an IFEval, GSM8K or MMLU test item is dropped, and so is an answer cut off at the token cap."""

import argparse
import json
import os
import re
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from datasets import Dataset, load_dataset
from openai import OpenAI

PROMPTS = "HuggingFaceH4/ultrachat_200k"
PROMPTS_SPLIT = "train_sft"
# (dataset, config, split, text column) of every test set the general-skills check scores.
EVAL_SETS = (
    ("google/IFEval", None, "train", "prompt"),
    ("openai/gsm8k", "main", "test", "question"),
    ("cais/mmlu", "all", "test", "question"),
)
OVERLAP_WORDS = 13
MAX_PROMPT_CHARS = 2000
SHUFFLE_SEED = 0
# The sampling Qwen recommends for Qwen3-4B-Instruct-2507.
TEMPERATURE, TOP_P, TOP_K = 0.7, 0.8, 20


def word_runs(text: str) -> set[tuple[str, ...]]:
    """Every run of `OVERLAP_WORDS` consecutive words in `text`, lowercased."""
    words = re.findall(r"\w+", text.lower())
    return {tuple(words[i : i + OVERLAP_WORDS]) for i in range(len(words) - OVERLAP_WORDS + 1)}


def eval_word_runs() -> set[tuple[str, ...]]:
    runs: set[tuple[str, ...]] = set()
    for name, config, split, column in EVAL_SETS:
        for text in load_dataset(name, config, split=split)[column]:
            runs |= word_runs(text)
    return runs


def pick_prompts(count: int, banned: set[tuple[str, ...]]) -> list[str]:
    """The first `count` short opening turns of the shuffled prompt set that share no word run with a test item."""
    picked = []
    for prompt in load_dataset(PROMPTS, split=PROMPTS_SPLIT).shuffle(seed=SHUFFLE_SEED)["prompt"]:
        if len(prompt) <= MAX_PROMPT_CHARS and not word_runs(prompt) & banned:
            picked.append(prompt)
            if len(picked) == count:
                return picked
    raise ValueError(f"only {len(picked)} prompts pass the filters, not {count}")


def answer(client: OpenAI, model: str, prompt: str, max_tokens: int) -> str | None:
    """The model's answer to `prompt`, or None when it was cut off at `max_tokens`."""
    response = client.chat.completions.create(
        model=model,
        messages=[{"role": "user", "content": prompt}],
        temperature=TEMPERATURE,
        top_p=TOP_P,
        max_tokens=max_tokens,
        extra_body={"top_k": TOP_K},
    )
    choice = response.choices[0]
    return None if choice.finish_reason == "length" else choice.message.content


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", required=True, help="the OpenAI-compatible endpoint serving the base model")
    parser.add_argument("--model", required=True, help="the served model's name")
    parser.add_argument("--api-key-env", default="OPENAI_API_KEY", help="the environment variable holding the key")
    parser.add_argument("--count", type=int, default=4000, help="prompts to answer")
    parser.add_argument("--max-tokens", type=int, default=2048, help="the longest answer kept")
    parser.add_argument("--concurrency", type=int, default=64)
    parser.add_argument("--out", type=Path, default=Path("data/chat-mix"), help="where the dataset is saved")
    args = parser.parse_args()
    client = OpenAI(base_url=args.base_url, api_key=os.environ[args.api_key_env])
    prompts = pick_prompts(args.count, eval_word_runs())
    with ThreadPoolExecutor(args.concurrency) as pool:
        answers = list(pool.map(lambda prompt: answer(client, args.model, prompt, args.max_tokens), prompts))
    rows = [
        {"messages": json.dumps([{"role": "user", "content": prompt}, {"role": "assistant", "content": reply}])}
        for prompt, reply in zip(prompts, answers, strict=True)
        if reply
    ]
    Dataset.from_list(rows).save_to_disk(str(args.out))
    sys.stdout.write(f"Saved {len(rows)} answers to {args.out}; {len(prompts) - len(rows)} were cut off\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
