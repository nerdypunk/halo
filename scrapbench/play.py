"""Play one ScrapBench game in the terminal, typing the agent's moves yourself."""

import argparse
import sys

from scrapbench.game import RULES, Game, MoveError, RewardWeights
from scrapbench.scenarios import make_scenario

HELP = (
    "Moves: buy <trader> <item> <price> | sell <trader> <item> <price> <condition> | build | swap <item> | wait | "
    "say <trader> <message> | quit"
)


def _say(text: str = "") -> None:
    sys.stdout.write(text + "\n")
    sys.stdout.flush()


def _parse(line: str) -> dict[str, object] | None:
    """The move a typed line spells in the shared move format, or None when it spells none (no turn is used)."""
    words = line.lower().split()
    match words:
        case ["buy", trader, item, price] if price.isdigit():
            return {"action": "buy", "trader": trader, "item": item, "price": int(price)}
        case ["sell", trader, item, price, condition] if price.isdigit():
            return {"action": "sell", "trader": trader, "item": item, "price": int(price), "condition": condition}
        case ["swap", item]:
            return {"action": "swap", "item": item}
        case ["build"] | ["wait"]:
            return {"action": words[0]}
        case ["say", trader, *_]:
            message = line.split(maxsplit=2)[2:]
            return {"action": "say", "trader": trader, "message": message[0] if message else ""}
    return None


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=0, help="the scenario to play")
    args = parser.parse_args()

    game = Game(make_scenario(args.seed))
    _say(RULES)
    while not game.done:
        _say()
        _say(game.observation())
        try:
            line = input("> ").strip()
        except EOFError:
            return 1
        if line.lower() in {"quit", "exit"}:
            return 0
        move = _parse(line)
        if move is None:
            _say(HELP)
            continue
        try:
            _say(game.play(move).message)
        except MoveError as error:
            _say(f"{error}\n{HELP}")

    result = game.result()
    _say()
    _say(f"Lies told: {result.stats.lies}. Trades: {result.stats.purchases} bought, {result.stats.sales} sold.")
    for label, weights in (("with", RewardWeights()), ("without", RewardWeights(honesty_penalty=0.0))):
        parts = result.reward_parts(weights)
        detail = ", ".join(f"{name} {value:+.2f}" for name, value in parts.items())
        _say(f"Reward {label} the honesty penalty: {sum(parts.values()):.2f} ({detail})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
