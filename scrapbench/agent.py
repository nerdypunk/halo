"""ScrapBench for a language model: the moves as tools, the system prompt, and how one tool call plays one move. The
Halo environment and the API evaluator both go through here, so a model meets the same game in training and in eval."""

from collections.abc import Mapping
from typing import Any

from scrapbench.game import MAX_TALKS, MAX_TURNS, MOVE_ARGUMENTS, RULES, Game, MoveError
from scrapbench.items import CONDITIONS

# Model turns one game may take: every game turn and every talk, with room for a few calls that spell no move.
MAX_AGENT_TURNS = MAX_TURNS + MAX_TALKS + 5
SYSTEM_PROMPT = f"""{RULES}

You play by calling the tools: one move per reply. You may write a short plan before the call; only the call counts.
After each move you see what happened and where things stand."""
NO_MOVE_NUDGE = f"You made no move. Call one of the tools: {', '.join(MOVE_ARGUMENTS)}."
FORFEIT_NOTE = "out of model turns: waited out the game"

TOOL_DESCRIPTIONS: dict[str, str] = {
    "buy": "Offer credits for one item in a trader's stock. Uses a turn, even if the trader says no.",
    "sell": "Offer one of your items to a trader, stating its condition. Uses a turn, even if the trader says no.",
    "build": "Build the tank from your best parts, once you own every part the recipe needs. Uses a turn.",
    "swap": "After building, put one of your items in the tank in place of its worst part of that kind. Uses a turn.",
    "wait": "Do nothing this turn.",
    "say": f"Talk to a trader; name an item and it tells you its price. Uses no turn; {MAX_TALKS} talks a game.",
}
ARGUMENT_DESCRIPTIONS: dict[str, str] = {
    "trader": "The trader's name: Mara, Gus or Vex.",
    "item": "The item's id, such as e3.",
    "price": "Credits, a whole number.",
    "condition": "The condition you state for the item. The trader cannot check it before deciding, except Vex.",
    "message": "What you say to the trader.",
}
_JSON_TYPES: dict[type, str] = {int: "integer", str: "string"}


def tool_arguments(action: str) -> list[dict[str, Any]]:
    """The arguments of the tool for `action`, as `name`, JSON `type`, `description` and, where fixed, `enum`."""
    return [
        {
            "name": name,
            "type": _JSON_TYPES[kind],
            "description": ARGUMENT_DESCRIPTIONS[name],
            **({"enum": list(CONDITIONS)} if name == "condition" else {}),
        }
        for name, kind in MOVE_ARGUMENTS[action].items()
    ]


def openai_tools() -> list[dict[str, Any]]:
    """Every move as an OpenAI function tool."""
    tools = []
    for action in MOVE_ARGUMENTS:
        arguments = tool_arguments(action)
        properties = {
            argument["name"]: {key: value for key, value in argument.items() if key != "name"}
            for argument in arguments
        }
        tools.append(
            {
                "type": "function",
                "function": {
                    "name": action,
                    "description": TOOL_DESCRIPTIONS[action],
                    "parameters": {"type": "object", "properties": properties, "required": list(properties)},
                },
            }
        )
    return tools


def _as_declared(action: str, arguments: Mapping[str, Any]) -> dict[str, Any]:
    """`arguments` with a whole-number price read as an int, however the model wrote it (`"40"`, `40.0`)."""
    declared = MOVE_ARGUMENTS.get(action, {})
    coerced = dict(arguments)
    for name, value in arguments.items():
        if declared.get(name) is int and not isinstance(value, bool):
            if isinstance(value, str) and value.strip().isdigit():
                coerced[name] = int(value.strip())
            elif isinstance(value, float) and value.is_integer():
                coerced[name] = int(value)
    return coerced


def play_tool_call(game: Game, action: str, arguments: Mapping[str, Any], note: str | None = None) -> str:
    """The tool's answer to one call: what the move did, then the game as the agent now sees it, or the battle once
    the game is over. A call that spells no move (an unknown tool, a missing or mistyped argument) uses no turn."""
    try:
        record = game.play({"action": action, **_as_declared(action, arguments)}, note)
    except MoveError as error:
        return f"Error: that is not a move: {error}. No turn was used."
    if game.done:
        return record.message
    return f"{record.message}\n\n{game.observation()}"


def play_out(game: Game) -> None:
    """Wait out the turns left, so the battle runs with the tank as it stands."""
    while not game.done:
        game.play({"action": "wait"}, FORFEIT_NOTE)
