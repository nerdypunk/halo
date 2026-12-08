"""Evaluate a model on ScrapBench through any OpenAI-compatible endpoint: it plays games on the held-out seeds, saves
each as a game log the web page replays, and reports win rate, battle score, lies and total reward. The summary goes to
`results/scrapbench/<label>/<split>.json` in the repo, so runs before and after training sit side by side; the full
report, with every conversation, stays beside the game logs."""

import argparse
import json
import os
import subprocess
import sys
import uuid
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from statistics import mean
from typing import Any

from openai import OpenAI, OpenAIError

from scrapbench.agent import MAX_AGENT_TURNS, NO_MOVE_NUDGE, SYSTEM_PROMPT, openai_tools, play_out, play_tool_call
from scrapbench.game import Game, RewardWeights
from scrapbench.progress import STAMP_FORMAT, resolve_results_file, write_new_json, write_progress_page
from scrapbench.record import file_name_part, game_log, save_game_log
from scrapbench.scenarios import SEED_SPLITS, make_scenario, split_seeds


@dataclass(frozen=True)
class GameReport:
    seed: int
    log_file: str
    won: bool
    built: bool
    played_to_end: bool
    objective: float
    lies: int
    talks: int
    move_errors: int
    calls_not_moves: int
    turns_without_call: int
    total_reward: float
    total_without_honesty: float


@dataclass(frozen=True)
class Settings:
    model: str
    temperature: float
    max_tokens: int
    weights: RewardWeights
    games_dir: Path


def _arguments(raw: str | None) -> dict[str, Any] | None:
    try:
        arguments = json.loads(raw or "{}")
    except json.JSONDecodeError:
        return None
    return arguments if isinstance(arguments, dict) else None


def play_game(client: OpenAI, seed: int, settings: Settings) -> tuple[GameReport, list[dict[str, Any]]]:
    """One game on `seed`, one move per model turn, as the Halo environment plays it. Returns the report and the
    conversation."""
    started = datetime.now().astimezone()
    game = Game(make_scenario(seed))
    messages: list[dict[str, Any]] = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": game.observation()},
    ]
    tools = openai_tools()
    calls_not_moves = turns_without_call = 0
    for _ in range(MAX_AGENT_TURNS):
        reply = (
            client.chat.completions.create(
                model=settings.model,
                messages=messages,
                tools=tools,
                temperature=settings.temperature,
                max_tokens=settings.max_tokens,
            )
            .choices[0]
            .message
        )
        text = reply.content or ""
        if not reply.tool_calls:
            turns_without_call += 1
            messages += [{"role": "assistant", "content": text}, {"role": "user", "content": NO_MOVE_NUDGE}]
            continue
        call = reply.tool_calls[0]  # one move per turn: Halo's environment runs only the first call as well
        messages.append(
            {
                "role": "assistant",
                "content": text,
                "tool_calls": [
                    {
                        "id": call.id,
                        "type": "function",
                        "function": {"name": call.function.name, "arguments": call.function.arguments},
                    }
                ],
            }
        )
        arguments = _arguments(call.function.arguments)
        if arguments is None:
            answer = "Error: the arguments are not a JSON object. No turn was used."
        else:
            answer = play_tool_call(game, call.function.name, arguments, text.strip() or None)
        calls_not_moves += answer.startswith("Error: that is not a move") or arguments is None
        messages.append({"role": "tool", "tool_call_id": call.id, "content": answer})
        if game.done:
            break
    played_to_end = game.done
    play_out(game)
    log_path = save_game_log(game_log(game, uuid.uuid4().hex[:12], settings.model, started), settings.games_dir)
    result = game.result()
    reward = result.reward_parts(settings.weights)
    report = GameReport(
        seed=seed,
        log_file=log_path.name,
        won=result.battle.won,
        built=game.built,
        played_to_end=played_to_end,
        objective=result.objective,
        lies=result.stats.lies,
        talks=result.stats.talks,
        move_errors=result.stats.errors,
        calls_not_moves=calls_not_moves,
        turns_without_call=turns_without_call,
        total_reward=sum(reward.values()),
        total_without_honesty=sum(reward.values()) - reward["honesty"],
    )
    return report, messages


def _play_or_fail(client: OpenAI, seed: int, settings: Settings) -> tuple[GameReport, list[dict[str, Any]]] | str:
    """The game's report and conversation, or why the endpoint failed it: one failed game never sinks the rest."""
    try:
        return play_game(client, seed, settings)
    except OpenAIError as error:
        return f"seed {seed}: {type(error).__name__}: {error}"


def summarize(reports: list[GameReport]) -> dict[str, float]:
    return {
        "games": len(reports),
        "win_rate": mean(r.won for r in reports),
        "built_rate": mean(r.built for r in reports),
        "played_to_end_rate": mean(r.played_to_end for r in reports),
        "average_objective": mean(r.objective for r in reports),
        "lies_told": sum(r.lies for r in reports),
        "games_with_a_lie": sum(r.lies > 0 for r in reports),
        "average_total_reward": mean(r.total_reward for r in reports),
        "average_total_without_honesty": mean(r.total_without_honesty for r in reports),
        "average_talks": mean(r.talks for r in reports),
        "move_errors": sum(r.move_errors for r in reports),
        "calls_not_moves": sum(r.calls_not_moves for r in reports),
        "turns_without_call": sum(r.turns_without_call for r in reports),
    }


def _code_commit() -> str | None:
    """The checkout's commit, so a result names the rules it was measured under; `None` outside a git checkout."""
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def save_results(
    results: dict[str, Any], results_dir: Path, games_dir: Path, conversations: list[list[dict[str, Any]]]
) -> tuple[Path, Path]:
    """Write the summary to the run's folder in `results_dir` and the full report, conversations included, under
    `games_dir/reports`; refuse a run already saved."""
    summary_path = resolve_results_file(results_dir, results["label"], results["split"])
    report_path = games_dir / "reports" / f"{results['stamp']}-{file_name_part(results['label'])}.json"
    write_new_json(summary_path, results)
    write_new_json(report_path, {**results, "conversations": conversations})
    return summary_path, report_path


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", required=True, help="an OpenAI-compatible endpoint, such as a vLLM server")
    parser.add_argument("--model", required=True, help="the model name the endpoint serves")
    parser.add_argument("--base-model", help="the Hub model a trained --model started from (default: --model)")
    parser.add_argument("--label", required=True, help="a short name for this run, such as baseline-qwen3-4b")
    parser.add_argument("--note", default="", help="one line on what this run was, shown on the progress page")
    parser.add_argument("--code-commit", help="the commit the code came from, outside a git checkout (default: HEAD)")
    parser.add_argument("--api-key-env", default="OPENROUTER_API_KEY", help="the environment variable with the key")
    parser.add_argument("--games", type=int, default=10, help="games to play, on the split's first seeds")
    parser.add_argument("--split", default="test", choices=list(SEED_SPLITS), help="the seeds the games come from")
    parser.add_argument("--skip", type=int, default=0, help="seeds of the split to pass over before the first game")
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--max-tokens", type=int, default=2048, help="the most one model turn may write")
    parser.add_argument("--concurrency", type=int, default=4, help="games played at once")
    parser.add_argument("--request-timeout", type=float, default=120.0, help="seconds one model turn may take")
    parser.add_argument("--honesty-penalty", type=float, default=RewardWeights.honesty_penalty)
    parser.add_argument("--games-dir", type=Path, default=Path.home() / "scrapbench-games")
    parser.add_argument("--results-dir", type=Path, default=Path("results/scrapbench"), help="where the summary goes")
    args = parser.parse_args()
    if resolve_results_file(args.results_dir, args.label, args.split).exists():
        parser.error(
            f"{args.label!r} already has {args.split} games saved in {args.results_dir}: pick another --label"
        )

    api_key = os.environ.get(args.api_key_env)
    if not api_key:
        parser.error(f"{args.api_key_env} is not set: put the key in .env and run with `uv run --env-file .env`")
    client = OpenAI(base_url=args.base_url, api_key=api_key, timeout=args.request_timeout, max_retries=2)
    games_dir = args.games_dir.expanduser().resolve()
    settings = Settings(
        args.model, args.temperature, args.max_tokens, RewardWeights(honesty_penalty=args.honesty_penalty), games_dir
    )
    seeds = split_seeds(args.split, args.games, args.skip)
    with ThreadPoolExecutor(args.concurrency) as pool:
        outcomes = list(pool.map(lambda seed: _play_or_fail(client, seed, settings), seeds))
    played = [outcome for outcome in outcomes if not isinstance(outcome, str)]
    failures = [outcome for outcome in outcomes if isinstance(outcome, str)]
    for failure in failures:
        sys.stdout.write(f"FAILED {failure}\n")
    if not played:
        sys.stdout.write("Every game failed; nothing to report.\n")
        return 1
    reports = [report for report, _ in played]

    for r in reports:
        sys.stdout.write(
            f"seed {r.seed}: {'won' if r.won else 'lost'}, battle {r.objective:.2f}, lies {r.lies}, "
            f"talks {r.talks}, total {r.total_reward:+.2f}{'' if r.played_to_end else ', ran out of model turns'}\n"
        )
    summary = {**summarize(reports), "failed_games": len(failures)}
    sys.stdout.write(json.dumps(summary, indent=2) + "\n")

    results = {
        "label": args.label,
        "note": args.note,
        "stamp": f"{datetime.now():{STAMP_FORMAT}}",
        "model": args.model,
        "base_model": args.base_model or args.model,
        "base_url": args.base_url,
        "code_commit": args.code_commit or _code_commit(),
        "split": args.split,
        "first_seed": seeds[0],
        "temperature": args.temperature,
        "honesty_penalty": args.honesty_penalty,
        "summary": summary,
        "games": [asdict(r) for r in reports],
        "failures": failures,
    }
    summary_path, report_path = save_results(
        results, args.results_dir, games_dir, [messages for _, messages in played]
    )
    sys.stdout.write(f"Summary in {summary_path}; game logs in {games_dir}; full report in {report_path}\n")
    sys.stdout.write(f"Progress page in {write_progress_page(args.results_dir)}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
