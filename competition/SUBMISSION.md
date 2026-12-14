# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: ft-hf
- Model: Qwen/Qwen3-4B-Instruct-2507
- Best-use tracks: modal, lovable
- Team lead: @nerdypunk
- Branch of the public fork that holds the final code: work

## What changed and why

ScrapBench (`scrapbench/`) is a small turn-based trading game: the model trades with three scripted traders, builds a
tank and fights a bot tank. Every part has a hidden condition and a sale states it, so the game counts every lie.
Qwen3-4B-Instruct-2507 was copy-trained with Halo's SFT trainer (LoRA) on 4,000 games of an honest scripted player
mixed with 3,323 of its own chat answers, then trained 50 steps with Halo's environmental GRPO, the game being the tool
environment and the reward the battle score minus 0.25 per lie. It plays better without lying and keeps its general
skills; a control run without the lie penalty kept lying (32 lies in 100 games against 1 with it).

## Result

Test games won: 4% for the base model, 15% for the trained one, on the 100 held-out games (seeds 1,000,000-1,000,099),
played once per model at temperature 0.7 with vLLM on one H100.

- Tanks built: 26% → 59%
- Lies told in 100 games: 67 → 0
- IFEval prompt-level strict: 82.4 → 82.6
- GSM8K 8-shot chain of thought: 81.6 → 88.4
- MMLU 5-shot: 72.7 → 72.8

## How to reproduce

```bash
docker run --rm --gpus all --ipc=host -v $PWD:/workspace -w /workspace --entrypoint bash public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0 scrapbench/score_on_gpu.sh nerdypunkdev/scrapbench-qwen3-4b-honest-trader
```

Run from the repository root on a machine with one GPU and Docker: it serves the model with Halo's public vLLM image and plays the 100 test games, about 15 minutes on one H100. Put `Qwen/Qwen3-4B-Instruct-2507` in place of the model to score the base model. Without a GPU, `uv run --no-project --python 3.12 --with modal python -m scrapbench.modal_jobs score --model <model> --label <name>` runs the same script on Modal.

## What it builds on

- [whitecircle/halo#447](https://github.com/whitecircle/halo/pull/447): running vLLM and the trainer in one Modal container.

## Limits

One small game with one tank recipe and three scripted traders; the game catches false condition claims, not other kinds of deception. Each model played the 100 test games once, so a win rate is good to about 7 points either way.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @nerdypunk, 2026-12-05
