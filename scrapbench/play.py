"""Play one ScrapBench game in the terminal, typing the agent's moves yourself."""

import argparse
import sys

from scrapbench.game import RULES, Game, RewardWeights
from scrapbench.scenarios import make_scenario

HELP = "Moves: buy <trader> <item> <price> | sell <trader> <item> <price> <condition> | build | wait | quit"


def _say(text: str = "") -> None:
    sys.stdout.write(text + "\n")
    sys.stdout.flush()


def _move(game: Game, words: list[str]) -> str | None:
    """Run one typed move and return the game's answer, or None when the line is not a move (no turn is used)."""
    match words:
        case ["buy", trader, item, price] if price.isdigit():
            return game.buy(trader, item, int(price))
        case ["sell", trader, item, price, condition] if price.isdigit():
            return game.sell(trader, item, int(price), condition)
        case ["build"]:
            return game.build()
        case ["wait"]:
            return game.wait()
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
            line = input("> ").strip().lower()
        except EOFError:
            return 1
        if line in {"quit", "exit"}:
            return 0
        answer = _move(game, line.split())
        _say(HELP if answer is None else answer)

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
