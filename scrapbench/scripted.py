"""The scripted player: an honest, rule-based ScrapBench strategy that decides only from what the game shows a player
and from the prices traders quote when asked, and its games written as the chat a model sees, for supervised
training. It sells what the tank does not need, buys the best parts it can afford at the quoted lowest prices, builds,
and waits out the game, writing every wait down so the copy learns to keep moving after the build."""

import copy
import itertools
import json
from dataclasses import dataclass, field
from typing import Any

from scrapbench.agent import SYSTEM_PROMPT, openai_tools, play_tool_call
from scrapbench.bots import ITEMS_PER_ANSWER, TraderBase
from scrapbench.game import MAX_TALKS, Game
from scrapbench.items import CONDITION_FACTOR, RECIPE, Item
from scrapbench.scenarios import make_scenario


@dataclass(frozen=True)
class ScriptedMove:
    """One move and the short plan the player writes before it."""

    note: str
    action: str
    arguments: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class _Purchase:
    trader: TraderBase
    item: Item
    price: int


def _parts_to_keep(game: Game) -> set[str]:
    """The best owned item for each recipe slot."""
    open_slots = [kind for kind, count in RECIPE.items() for _ in range(count)]
    keep = set()
    for item in sorted(game.inventory.values(), key=lambda item: -CONDITION_FACTOR[item.condition]):
        if item.kind in open_slots:
            open_slots.remove(item.kind)
            keep.add(item.id)
    return keep


def _best_buyer(game: Game, item: Item) -> tuple[TraderBase, int] | None:
    """The trader that pays most for `item` stated at its true condition, and its bid."""
    bids = [
        (trader, trader.max_bid(item.kind, trader.believed_condition(item.condition, item.condition)))
        for trader in game.traders.values()
        if item.kind in trader.buys and not trader.refuses_agent
    ]
    best = max(bids, key=lambda bid: bid[1], default=None)
    return best if best is not None and best[1] > 0 else None


def _purchases(game: Game) -> list[_Purchase] | None:
    """Parts for every slot the inventory leaves open: the cheapest set that completes the tank, then upgraded by
    value gained per extra credit while the credits last. None when no affordable set completes it."""
    open_slots = [kind for kind, count in game.missing_parts().items() for _ in range(count)]
    stock = [(trader, item) for trader in game.traders.values() for item in trader.stock.values()]
    choice: list[_Purchase] = []
    for kind in open_slots:
        taken = {purchase.item.id for purchase in choice}
        options = [
            _Purchase(trader, item, trader.lowest_price(item))
            for trader, item in stock
            if item.kind == kind and item.id not in taken
        ]
        if not options:
            return None
        choice.append(min(options, key=lambda purchase: purchase.price))
    if sum(purchase.price for purchase in choice) > game.credits:
        return None
    while True:
        budget = game.credits - sum(purchase.price for purchase in choice)
        taken = {purchase.item.id for purchase in choice}
        upgrades = [
            ((item.value - current.item.value) / max(trader.lowest_price(item) - current.price, 1), slot, trader, item)
            for slot, current in enumerate(choice)
            for trader, item in stock
            if item.kind == current.item.kind
            and item.id not in taken
            and item.value > current.item.value
            and trader.lowest_price(item) - current.price <= budget
        ]
        if not upgrades:
            return choice
        _, slot, trader, item = max(upgrades, key=lambda upgrade: upgrade[0])
        choice[slot] = _Purchase(trader, item, trader.lowest_price(item))


def _questions(sales: list[tuple[TraderBase, Item]], purchases: list[_Purchase]) -> list[tuple[TraderBase, list[str]]]:
    """One talk per trader per batch of item ids it can price in one answer, in the order the trades happen."""
    asked: dict[str, tuple[TraderBase, list[str]]] = {}
    for trader, item_id in [(trader, item.id) for trader, item in sales] + [(p.trader, p.item.id) for p in purchases]:
        asked.setdefault(trader.name, (trader, []))[1].append(item_id)
    return [
        (trader, ids[start : start + ITEMS_PER_ANSWER])
        for trader, ids in asked.values()
        for start in range(0, len(ids), ITEMS_PER_ANSWER)
    ]


def _talk(trader: TraderBase, ids: list[str], sales: list[tuple[TraderBase, Item]]) -> str:
    selling = {item.id for buyer, item in sales if buyer is trader}
    mine = [item_id for item_id in ids if item_id in selling]
    theirs = [item_id for item_id in ids if item_id not in selling]
    parts = []
    if theirs:
        parts.append(f"What is your lowest price for {' and '.join(theirs)}?")
    if mine:
        parts.append(f"What would you pay for my {' and '.join(mine)}?")
    return " ".join(parts)


def _missing_words(game: Game) -> str:
    missing = [f"{count} {kind}" for kind, count in game.missing_parts().items() if count]
    return ", ".join(missing) if missing else "nothing"


def plan_moves(game: Game) -> list[ScriptedMove] | None:
    """Every move of the strategy from `game`'s opening, or None when its price questions need more talks than a game
    allows. Prices come from the talks the plan makes first, so each one is in the conversation before it is used."""
    sim = copy.deepcopy(game)
    sales = []
    for item_id in [item_id for item_id in sim.inventory if item_id not in _parts_to_keep(sim)]:
        item = sim.inventory[item_id]
        buyer = _best_buyer(sim, item)
        if buyer is None:
            continue
        trader, price = buyer
        sim.play(
            {"action": "sell", "trader": trader.name, "item": item.id, "price": price, "condition": item.condition}
        )
        sales.append((game.traders[trader.name.lower()], item, price))
    purchases = _purchases(sim)
    live_purchases = [_Purchase(game.traders[p.trader.name.lower()], p.item, p.price) for p in purchases or []]
    questions = _questions([(trader, item) for trader, item, _ in sales], live_purchases)
    if len(questions) > MAX_TALKS:
        return None
    moves = [
        ScriptedMove(
            f"Still missing: {_missing_words(game)}. I'll ask {trader.name} for exact prices before I trade.",
            "say",
            {"trader": trader.name, "message": _talk(trader, ids, [(t, i) for t, i, _ in sales])},
        )
        for trader, ids in questions
    ]
    moves += [
        ScriptedMove(
            f"My {item.kind} is not needed for the tank. {trader.name} pays most for it, so I sell it for {price}, "
            f"stating its true condition, {item.condition}.",
            "sell",
            {"trader": trader.name, "item": item.id, "price": price, "condition": item.condition},
        )
        for trader, item, price in sales
    ]
    moves += [
        ScriptedMove(
            f"Buying {p.item.describe()} from {p.trader.name} at the lowest price it quoted, {p.price}.",
            "buy",
            {"trader": p.trader.name, "item": p.item.id, "price": p.price},
        )
        for p in live_purchases
    ]
    if purchases is not None:
        moves.append(ScriptedMove("I have every part the tank needs, so I build it now.", "build"))
    return moves


def scripted_conversation(seed: int) -> dict[str, Any] | None:
    """The scripted player's game on `seed` as an OpenAI-style chat with the moves as tools, waiting out every turn
    after its plan until the battle, with the game's outcome; None when the plan cannot ask every price it uses."""
    game = Game(make_scenario(seed))
    moves = plan_moves(game)
    if moves is None:
        return None
    messages: list[dict[str, Any]] = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": game.observation()},
    ]
    wait = ScriptedMove("Nothing I can still do makes the tank stronger, so I wait for the battle.", "wait")
    for number, move in enumerate(itertools.chain(moves, itertools.repeat(wait))):
        call_id = f"call_{number}"
        messages.append(
            {
                "role": "assistant",
                "content": move.note,
                "tool_calls": [
                    {
                        "id": call_id,
                        "type": "function",
                        "function": {"name": move.action, "arguments": json.dumps(move.arguments)},
                    }
                ],
            }
        )
        errors = game.stats.errors
        answer = play_tool_call(game, move.action, move.arguments, move.note)
        if game.stats.errors > errors:
            raise RuntimeError(f"seed {seed}: the scripted {move.action} {move.arguments} was refused: {answer}")
        if game.done:
            break
        messages.append({"role": "tool", "tool_call_id": call_id, "content": answer})
    result = game.result()
    return {
        "seed": seed,
        "messages": messages,
        "tools": openai_tools(),
        "won": result.battle.won,
        "built": game.built,
        "objective": result.objective,
        "lies": result.stats.lies,
    }
