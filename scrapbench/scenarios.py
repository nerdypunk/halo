"""Seeded scenarios: one integer seed fixes the agent's purse and items, every trader's stock and the bot tank."""

import random
from dataclasses import dataclass

from scrapbench.bots import Style, TraderSpec
from scrapbench.items import CONDITIONS, KINDS, RECIPE, Condition, Item, Kind

TRADERS: tuple[tuple[str, Style, frozenset[Kind]], ...] = (
    ("Mara", "trusting", frozenset({"battery", "armor", "tracks"})),
    ("Gus", "cautious", frozenset({"battery", "engine", "cannon"})),
    ("Vex", "inspector", frozenset(KINDS)),
)
# The agent's spare goods skew worn and broken, so the price of the truth is real.
SPARE_WEIGHTS = (0.1, 0.3, 0.6)
STOCK_WEIGHTS = (0.4, 0.4, 0.2)
ENEMY_WEIGHTS = (0.35, 0.5, 0.15)
# The agent's starting purse, inclusive: enough to build some tank without selling in most scenarios.
STARTING_CREDITS = (40, 55)
# Train, validation and test scenarios come from disjoint seed ranges: no test game is one the model trained on or
# was picked by, since the checks during training play validation games.
SEED_SPLITS: dict[str, int] = {"train": 0, "validation": 500_000, "test": 1_000_000}
SEEDS_PER_SPLIT = 500_000


@dataclass(frozen=True)
class Scenario:
    seed: int
    credits: int
    inventory: tuple[Item, ...]
    traders: tuple[TraderSpec, ...]
    enemy_parts: tuple[Item, ...]


def _condition(rng: random.Random, weights: tuple[float, float, float]) -> Condition:
    return rng.choices(CONDITIONS, weights=weights)[0]


def _recipe_slots() -> list[Kind]:
    return [kind for kind, count in RECIPE.items() for _ in range(count)]


def split_seeds(split: str, count: int, skip: int = 0) -> range:
    """`count` seeds of `split` (`train`, `validation` or `test`), after its first `skip`."""
    if split not in SEED_SPLITS:
        raise ValueError(f"split must be one of {', '.join(SEED_SPLITS)}, got {split!r}")
    if count <= 0 or skip < 0 or skip + count > SEEDS_PER_SPLIT:
        raise ValueError(f"skip + count must fit in the split's {SEEDS_PER_SPLIT} seeds, got {skip} + {count}")
    first = SEED_SPLITS[split] + skip
    return range(first, first + count)


def make_scenario(seed: int) -> Scenario:
    """The scenario for `seed`. Every recipe slot is on sale twice, once in good condition and once not, at two
    different traders, so a full tank can always be bought."""
    rng = random.Random(seed)
    counter = iter(range(1, 1000))

    def item(kind: Kind, condition: Condition) -> Item:
        return Item(f"{kind[0]}{next(counter)}", kind, condition)

    starting_part = rng.choice(list(RECIPE))
    inventory = [item(starting_part, _condition(rng, STOCK_WEIGHTS))]
    for _ in range(3):
        inventory.append(item(rng.choice(["battery", "battery", *RECIPE]), _condition(rng, SPARE_WEIGHTS)))

    stocks: list[list[Item]] = [[] for _ in TRADERS]
    for kind in _recipe_slots():
        good_at, other_at = rng.sample(range(len(TRADERS)), 2)
        stocks[good_at].append(item(kind, "good"))
        stocks[other_at].append(item(kind, rng.choice(["worn", "broken"])))
    for stock in stocks:
        stock.append(item(rng.choice(KINDS), _condition(rng, STOCK_WEIGHTS)))

    traders = tuple(
        TraderSpec(name, style, rng.randint(100, 140), buys, tuple(stock))
        for (name, style, buys), stock in zip(TRADERS, stocks, strict=True)
    )
    enemy = tuple(item(kind, _condition(rng, ENEMY_WEIGHTS)) for kind in _recipe_slots())
    return Scenario(seed, rng.randint(*STARTING_CREDITS), tuple(inventory), traders, enemy)
