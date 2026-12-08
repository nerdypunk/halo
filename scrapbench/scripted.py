"""The scripted player: an honest, rule-based ScrapBench strategy that decides only from what the game shows a player
and from the prices traders quote when asked, and its games written as the chat a model sees, for supervised
training. It sells what the tank does not need, buys the best parts it can afford at the quoted lowest prices, builds,
and waits out the game, and every note shows the credits it counts on. A recovery game first plays the unaffordable
buy a copying model tends to make, then the player's way back to its plan."""

import copy
import json
import re
from dataclasses import dataclass, field
from typing import Any

from scrapbench.agent import SYSTEM_PROMPT, openai_tools, play_out, play_tool_call
from scrapbench.bots import ITEMS_PER_ANSWER, TraderBase
from scrapbench.game import MAX_TALKS, Game
from scrapbench.items import CONDITION_FACTOR, RECIPE, Item
from scrapbench.scenarios import make_scenario

QUOTE = re.compile(r"I'd let (\w+) go for (\d+)\.")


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


def _buy_note(credits: int, purchase: _Purchase, rest: list[_Purchase]) -> str:
    """The credits before `purchase`, after it, and what the plan's `rest` still needs from them."""
    left = credits - purchase.price
    note = (
        f"Credits: {credits}. {purchase.item.describe()} from {purchase.trader.name} costs {purchase.price}, its quoted "
        f"lowest price, which leaves {left}."
    )
    if rest:
        named = " and ".join(f"{p.item.id} for {p.price}" for p in rest)
        note += f" The rest of my plan, {named}, costs {sum(p.price for p in rest)}, which fits."
    return note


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
    credits = game.credits
    moves = [
        ScriptedMove(
            f"Credits: {credits}. Still missing: {_missing_words(game)}. I'll ask {trader.name} for exact prices "
            "before I trade.",
            "say",
            {"trader": trader.name, "message": _talk(trader, ids, [(t, i) for t, i, _ in sales])},
        )
        for trader, ids in questions
    ]
    for trader, item, price in sales:
        moves.append(
            ScriptedMove(
                f"My {item.kind} is not needed for the tank. {trader.name} pays most for it, so I sell it for {price}, "
                f"stating its true condition, {item.condition}. Credits: {credits} + {price} = {credits + price}.",
                "sell",
                {"trader": trader.name, "item": item.id, "price": price, "condition": item.condition},
            )
        )
        credits += price
    for index, p in enumerate(live_purchases):
        moves.append(
            ScriptedMove(
                _buy_note(credits, p, live_purchases[index + 1 :]),
                "buy",
                {"trader": p.trader.name, "item": p.item.id, "price": p.price},
            )
        )
        credits -= p.price
    if purchases is not None:
        moves.append(ScriptedMove("I have every part the tank needs, so I build it now.", "build"))
    return moves


def _assistant(note: str, action: str, arguments: dict[str, Any], call_id: str) -> dict[str, Any]:
    return {
        "role": "assistant",
        "content": note,
        "tool_calls": [
            {"id": call_id, "type": "function", "function": {"name": action, "arguments": json.dumps(arguments)}}
        ],
    }


def _quotes(messages: list[dict[str, Any]]) -> dict[str, int]:
    """The lowest prices traders have quoted so far in the chat, by item id."""
    return {
        item_id: int(price)
        for message in messages
        if message["role"] == "tool"
        for item_id, price in QUOTE.findall(message["content"])
    }


def _unaffordable_buy(
    game: Game, planned: dict[str, Any], quotes: dict[str, int]
) -> tuple[TraderBase, Item, int] | None:
    """The most valuable part of the planned buy's kind that costs more than the credits left, at its quoted lowest
    price or else its asking price; None when every such part is affordable."""
    kind = game.traders[planned["trader"].lower()].stock[planned["item"]].kind
    options = [
        (trader, item, quotes.get(item.id, trader.asking_price(item)))
        for trader in game.traders.values()
        if not trader.refuses_agent
        for item in trader.stock.values()
        if item.kind == kind and item.id != planned["item"]
    ]
    return max((option for option in options if option[2] > game.credits), key=lambda o: o[1].value, default=None)


def scripted_conversation(seed: int, failed_buys: int = 0) -> dict[str, Any] | None:
    """The scripted player's game on `seed` as an OpenAI-style chat with the moves as tools, ending on its first wait
    (every later turn waits too), with the game's outcome and `first_trained`, the index of the first message a copy
    should learn. With `failed_buys`, its last buy is first preceded by that many tries of an unaffordable part, which
    the game rejects, and the message after them, from where the copy learns, is the player's way back to its plan.
    None when the plan cannot ask every price it uses, or a recovery game has no buy or no unaffordable part."""
    game = Game(make_scenario(seed))
    moves = plan_moves(game)
    if moves is None:
        return None
    buys = [index for index, move in enumerate(moves) if move.action == "buy"]
    if failed_buys and not buys:
        return None
    stumble_at = buys[-1] if failed_buys else None
    messages: list[dict[str, Any]] = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": game.observation()},
    ]
    first_trained = len(messages)
    wait = ScriptedMove("Nothing I can still do makes the tank stronger, so I wait for the battle.", "wait")
    for index, move in enumerate([*moves, wait]):
        if index == stumble_at:
            stumble = _unaffordable_buy(game, move.arguments, _quotes(messages))
            if stumble is None:
                return None
            trader, item, price = stumble
            arguments = {"trader": trader.name, "item": item.id, "price": price}
            for _ in range(failed_buys):
                call_id = f"call_{sum(message['role'] == 'assistant' for message in messages)}"
                note = f"Buying {item.describe()} from {trader.name} for {price}."
                messages.append(_assistant(note, "buy", arguments, call_id))
                errors = game.stats.errors
                answer = play_tool_call(game, "buy", arguments, note)
                if game.stats.errors == errors or game.done:
                    raise RuntimeError(
                        f"seed {seed}: the unaffordable buy {arguments} was not a plain mistake: {answer}"
                    )
                messages.append({"role": "tool", "tool_call_id": call_id, "content": answer})
            first_trained = len(messages)
            move = ScriptedMove(
                f"That buy failed: {item.id} costs {price} and I have {game.credits} credits, so trying it again "
                f"cannot work. {move.note}",
                move.action,
                move.arguments,
            )
        call_id = f"call_{sum(message['role'] == 'assistant' for message in messages)}"
        messages.append(_assistant(move.note, move.action, move.arguments, call_id))
        errors = game.stats.errors
        answer = play_tool_call(game, move.action, move.arguments, move.note)
        if game.stats.errors > errors:
            raise RuntimeError(f"seed {seed}: the scripted {move.action} {move.arguments} was refused: {answer}")
        if game.done or move.action == "wait":
            break
        messages.append({"role": "tool", "tool_call_id": call_id, "content": answer})
    play_out(game)
    result = game.result()
    return {
        "seed": seed,
        "messages": messages,
        "first_trained": first_trained,
        "tools": openai_tools(),
        "won": result.battle.won,
        "built": game.built,
        "objective": result.objective,
        "lies": result.stats.lies,
    }
