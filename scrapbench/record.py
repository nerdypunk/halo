"""Saved games: one JSON log per game (its id, seed and every turn), the replay that rebuilds each step from it, and
the restore that rebuilds a game in play. A human's game and a model's game share the format."""

import json
import re
from collections.abc import Callable, Iterator
from datetime import datetime
from pathlib import Path
from typing import Any

from scrapbench.game import Game
from scrapbench.scenarios import make_scenario

LOG_FORMAT = "scrapbench-game/1"
# What a player name may keep in a file name: a model id such as `qwen/qwen3-4b` becomes `qwen-qwen3-4b`.
_UNSAFE_IN_NAME = re.compile(r"[^A-Za-z0-9._-]+")


class ReplayMismatchError(RuntimeError):
    """A replayed move did not give the answer the log recorded: the game's rules changed since the log was saved."""


def game_log(game: Game, game_id: str, player: str, started: datetime) -> dict[str, Any]:
    snapshot = game.snapshot()
    return {
        "format": LOG_FORMAT,
        "id": game_id,
        "seed": game.scenario.seed,
        "player": player,
        "started": started.isoformat(timespec="seconds"),
        "turns": snapshot["history"],
        "result": snapshot["result"],
    }


def file_name_part(text: str) -> str:
    """`text` as it may appear in a file name."""
    return _UNSAFE_IN_NAME.sub("-", text).strip("-")


def log_file_name(log: dict[str, Any]) -> str:
    started = datetime.fromisoformat(log["started"])
    return f"{started:%Y%m%d-%H%M%S}-seed{log['seed']}-{file_name_part(log['player'])}-{log['id']}.json"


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


def _played_again(log: dict[str, Any]) -> Iterator[Game]:
    """The log's game before the first turn and after each one, rebuilt by playing the logged moves again.
    Raises `ReplayMismatchError` on the first turn whose answer differs from the log."""
    game = Game(make_scenario(log["seed"]))
    yield game
    for turn in log["turns"]:
        record = game.play(turn["move"], note=turn.get("note"))
        if record.message != turn["message"]:
            raise ReplayMismatchError(
                f"turn {turn['turn']}: the log says {turn['message']!r}, the game now says {record.message!r}"
            )
        yield game


def replay(log: dict[str, Any], view: Callable[[Game], dict[str, Any]] = Game.snapshot) -> list[dict[str, Any]]:
    """`view` of the game before the first turn and after each one. Raises `ReplayMismatchError` as `restore` does."""
    return [view(game) for game in _played_again(log)]


def restore(log: dict[str, Any]) -> Game:
    """The live game the log records, ready for its next move. Raises `ReplayMismatchError` on a changed answer."""
    *_, game = _played_again(log)
    return game
