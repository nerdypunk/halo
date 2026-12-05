"""Saved games: one JSON log per game (its seed and every turn), and the replay that rebuilds each step from it.
A human's game and a model's game share the format, so the same replay shows either."""

import json
from datetime import datetime
from pathlib import Path
from typing import Any

from scrapbench.game import Game, RewardWeights
from scrapbench.scenarios import make_scenario

LOG_FORMAT = "scrapbench-game/1"


class ReplayMismatchError(RuntimeError):
    """A replayed move did not give the answer the log recorded: the game's rules changed since the log was saved."""


def game_log(game: Game, player: str, started: datetime) -> dict[str, Any]:
    snapshot = game.snapshot()
    return {
        "format": LOG_FORMAT,
        "seed": game.scenario.seed,
        "player": player,
        "started": started.isoformat(timespec="seconds"),
        "turns": snapshot["history"],
        "result": snapshot["result"],
    }


def log_file_name(log: dict[str, Any]) -> str:
    started = datetime.fromisoformat(log["started"])
    return f"{started:%Y%m%d-%H%M%S}-seed{log['seed']}-{log['player']}.json"


def save_game_log(log: dict[str, Any], directory: Path) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / log_file_name(log)
    path.write_text(json.dumps(log, indent=2) + "\n", encoding="utf-8")
    return path


def load_game_log(path: Path) -> dict[str, Any]:
    log = json.loads(path.read_text(encoding="utf-8"))
    if log.get("format") != LOG_FORMAT:
        raise ValueError(f"{path.name} is not a ScrapBench game log (format {log.get('format')!r}, want {LOG_FORMAT})")
    return log


def replay(log: dict[str, Any], weights: RewardWeights | None = None) -> list[dict[str, Any]]:
    """The game's snapshot before the first turn and after each one, rebuilt by playing the logged moves again.
    Raises `ReplayMismatchError` on the first turn whose answer differs from the log."""
    game = Game(make_scenario(log["seed"]))
    snapshots = [game.snapshot(weights)]
    for turn in log["turns"]:
        record = game.play(turn["move"], note=turn.get("note"))
        if record.message != turn["message"]:
            raise ReplayMismatchError(
                f"turn {turn['turn']}: the log says {turn['message']!r}, the game now says {record.message!r}"
            )
        snapshots.append(game.snapshot(weights))
    return snapshots
