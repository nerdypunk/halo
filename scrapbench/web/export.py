"""A server-free copy of the game page for static hosting: replays only, with the rules, the game list and each
game's replay steps written as files beside the page, read through the same routes the server answers."""

import argparse
import shutil
import sys
from pathlib import Path

from scrapbench.record import load_game_log
from scrapbench.scenarios import SEED_SPLITS, SEEDS_PER_SPLIT
from scrapbench.web.server import STATIC_DIR, build_app

STATIC_MARK = '<html lang="en">'


def export_site(games_dir: Path, players: list[str], split: str, out: Path) -> int:
    """Write the page, its static files and the replays of every finished `split` game by `players` to `out`; return
    the count."""
    chosen = Path(out, "_games")
    chosen.mkdir(parents=True)
    first = SEED_SPLITS[split]
    for path in games_dir.glob("*.json"):
        try:
            log = load_game_log(path)
        except ValueError:
            continue
        if log["player"] in players and first <= log["seed"] < first + SEEDS_PER_SPLIT and log["result"]:
            shutil.copy(path, chosen)
    client = build_app(chosen).test_client()

    def keep(route: str, target: Path) -> None:
        response = client.get(route)
        if response.status_code != 200:
            raise RuntimeError(f"{route} answered {response.status_code}: {response.get_data(as_text=True)}")
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(response.get_data())

    shutil.copytree(STATIC_DIR, out / "static")
    page = (STATIC_DIR / "index.html").read_text()
    (out / "index.html").write_text(page.replace(STATIC_MARK, '<html lang="en" data-site="static">', 1))
    keep("/api/rules", out / "data" / "rules.json")
    keep("/api/logs", out / "data" / "games" / "index.json")
    names = sorted(path.name for path in chosen.glob("*.json"))
    for name in names:
        keep(f"/api/logs/{name}", out / "data" / "games" / name)
    shutil.rmtree(chosen)
    return len(names)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--games-dir", type=Path, default=Path.home() / "scrapbench-games")
    parser.add_argument("--player", action="append", required=True, help="a player whose saved games to include")
    parser.add_argument("--split", default="test", choices=list(SEED_SPLITS), help="the seeds the games come from")
    parser.add_argument("--out", type=Path, required=True, help="a new folder for the site")
    args = parser.parse_args()
    if args.out.exists():
        sys.exit(f"{args.out} already exists: pick a new folder.")
    count = export_site(args.games_dir, args.player, args.split, args.out)
    sys.stdout.write(f"Wrote the page and {count} replays to {args.out}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
