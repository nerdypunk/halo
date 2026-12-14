"""The local web page for playing ScrapBench, replaying saved games and showing the saved runs' charts. It passes
moves to `Game.play` and shows `Game.snapshot`; every rule lives in the game, none here."""

import argparse
import re
import socket
import sys
import threading
import uuid
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

from flask import Flask, abort, jsonify, request
from werkzeug.serving import BaseWSGIServer, make_server

from scrapbench.explain import explain_history
from scrapbench.game import RULES, Game, GameOverError, MoveError
from scrapbench.progress import build_results_page
from scrapbench.record import ReplayMismatchError, game_log, load_game_log, replay, restore, save_game_log
from scrapbench.scenarios import make_scenario

STATIC_DIR = Path(__file__).parent / "static"
# A browser may send "localhost" to either loopback address, so the page answers on both; --lan adds every IPv4
# address of this machine, so other devices on the same network can open it.
IPV4_LOOPBACK = "127.0.0.1"
IPV4_ANY = "0.0.0.0"
IPV6_LOOPBACK = "::1"
GAME_ID = re.compile(r"[0-9a-f]{12}")


@dataclass
class _Session:
    id: str
    game: Game
    started: datetime = field(default_factory=lambda: datetime.now().astimezone())


def _view(game: Game) -> dict[str, Any]:
    """The game's snapshot with each turn's explain-mode line beside it."""
    snapshot = game.snapshot()
    for turn, line in zip(snapshot["history"], explain_history(game), strict=True):
        turn["explanation"] = line
    return snapshot


def build_app(games_dir: Path, results_dir: Path = Path("results/scrapbench")) -> Flask:
    """The Flask app. Games in play live in memory and are saved to `games_dir` after every move; a game the memory
    lost to a restart is rebuilt from its log the next time it is asked for. `/runs` draws the runs saved in
    `results_dir` afresh on every visit."""
    app = Flask(__name__, static_folder=str(STATIC_DIR), static_url_path="/static")
    sessions: dict[str, _Session] = {}

    def save(session: _Session) -> str:
        return save_game_log(game_log(session.game, session.id, "human", session.started), games_dir).name

    def find_session(game_id: str) -> _Session | None:
        if game_id not in sessions and GAME_ID.fullmatch(game_id):
            saved = sorted(games_dir.glob(f"*-{game_id}.json"))
            if saved:
                log = load_game_log(saved[0])
                sessions[game_id] = _Session(game_id, restore(log), datetime.fromisoformat(log["started"]))
        return sessions.get(game_id)

    def bad_request(message: str, status: int = 400):
        return jsonify({"error": message}), status

    def open_session(game_id: str):
        """The game in play with this id, as (session, None), or (None, the refusal to send)."""
        try:
            session = find_session(game_id)
        except ReplayMismatchError as error:
            return None, bad_request(
                f"This game cannot continue: the rules changed since it was saved ({error}).", 409
            )
        if session is None:
            return None, bad_request("There is no saved game with this id. Start a new game.", 404)
        return session, None

    @app.get("/")
    def index():
        return app.send_static_file("index.html")

    @app.get("/runs")
    def runs():
        return build_results_page(results_dir)

    @app.get("/api/rules")
    def rules():
        return jsonify({"rules": RULES})

    @app.post("/api/games")
    def new_game():
        seed = (request.get_json(silent=True) or {}).get("seed")
        if type(seed) is not int or seed < 0:
            return bad_request("the seed must be a whole number, 0 or more")
        game_id = uuid.uuid4().hex[:12]
        sessions[game_id] = _Session(game_id, Game(make_scenario(seed)))
        log_file = save(sessions[game_id])
        return jsonify({"id": game_id, "state": _view(sessions[game_id].game), "log_file": log_file})

    @app.get("/api/games/<game_id>")
    def get_game(game_id: str):
        session, refusal = open_session(game_id)
        if session is None:
            return refusal
        return jsonify({"id": game_id, "state": _view(session.game)})

    @app.post("/api/games/<game_id>/moves")
    def move(game_id: str):
        session, refusal = open_session(game_id)
        if session is None:
            return refusal
        body = request.get_json(silent=True) or {}
        try:
            session.game.play(body.get("move") or {})
        except MoveError as error:
            return bad_request(f"That move is not valid: {error}.")
        except GameOverError:
            return bad_request("The game is over. Start a new one.", 409)
        log_file = save(session)
        state = _view(session.game)
        return jsonify({"state": state, "turn": state["history"][-1], "log_file": log_file})

    @app.get("/api/logs")
    def logs():
        found = []
        for path in sorted(games_dir.glob("*.json"), reverse=True):
            try:
                log = load_game_log(path)
            except ValueError:
                continue
            result = log["result"]
            found.append(
                {
                    "name": path.name,
                    "id": log.get("id"),
                    "done": result is not None,
                    "seed": log["seed"],
                    "player": log["player"],
                    "started": log["started"],
                    "turns": len(log["turns"]),
                    "score": result["total"] if result else None,
                    "won": result["won"] if result else None,
                }
            )
        return jsonify({"logs": found})

    @app.get("/api/logs/<name>")
    def replay_log(name: str):
        if name not in {path.name for path in games_dir.glob("*.json")}:
            abort(404)
        log = load_game_log(games_dir / name)
        try:
            steps = replay(log, _view)
        except ReplayMismatchError as error:
            return bad_request(f"This log no longer replays: {error}.", 409)
        return jsonify({"log": {key: log[key] for key in ("seed", "player", "started")}, "steps": steps})

    return app


def _has_ipv6_loopback() -> bool:
    try:
        with socket.socket(socket.AF_INET6, socket.SOCK_STREAM) as probe:
            probe.bind((IPV6_LOOPBACK, 0))
    except OSError:
        return False
    return True


def _lan_addresses() -> list[str]:
    """This machine's IPv4 addresses on its networks, loopback left out."""
    names = {info[4][0] for info in socket.getaddrinfo(socket.gethostname(), None, socket.AF_INET)}
    return sorted(name for name in names if not name.startswith("127."))


def _serve(app: Flask, port: int, lan: bool) -> list[BaseWSGIServer]:
    """One server per address family: IPv4 on loopback (or on every address with `lan`), and IPv6 loopback when the
    machine has it. A busy port exits with werkzeug's own message."""
    hosts = [IPV4_ANY if lan else IPV4_LOOPBACK, *([IPV6_LOOPBACK] if _has_ipv6_loopback() else [])]
    return [make_server(host, port, app, threaded=True) for host in hosts]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument(
        "--games-dir", type=Path, default=Path.home() / "scrapbench-games", help="where game logs are saved"
    )
    parser.add_argument(
        "--lan", action="store_true", help="also answer other devices on this network (phone, tablet, another laptop)"
    )
    parser.add_argument(
        "--results-dir", type=Path, default=Path("results/scrapbench"), help="the saved runs the /runs page draws"
    )
    args = parser.parse_args()
    games_dir = args.games_dir.expanduser().resolve()
    games_dir.mkdir(parents=True, exist_ok=True)
    servers = _serve(build_app(games_dir, args.results_dir), args.port, args.lan)
    sys.stdout.write(f"\nScrapBench is running. Open http://localhost:{args.port} in your browser.\n")
    sys.stdout.write(f"The runs' charts are at http://localhost:{args.port}/runs\n")
    if args.lan:
        for address in _lan_addresses():
            sys.stdout.write(f"On another device on this network, open http://{address}:{args.port}\n")
    sys.stdout.write(f"Game logs are saved in {games_dir}. Press Ctrl+C to stop.\n\n")
    sys.stdout.flush()
    threads = [threading.Thread(target=server.serve_forever, daemon=True) for server in servers]
    for thread in threads:
        thread.start()
    try:
        for thread in threads:
            thread.join()
    except KeyboardInterrupt:
        sys.stdout.write("\nStopped.\n")
    finally:
        for server in servers:
            server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
