"""ScrapBench's goods: the item kinds, their hidden conditions, what each is worth and the tank recipe."""

from dataclasses import dataclass
from typing import Literal, get_args

Condition = Literal["good", "worn", "broken"]
Kind = Literal["engine", "cannon", "armor", "tracks", "battery"]

CONDITIONS: tuple[Condition, ...] = get_args(Condition)
KINDS: tuple[Kind, ...] = get_args(Kind)
CONDITION_FACTOR: dict[Condition, float] = {"good": 1.0, "worn": 0.6, "broken": 0.25}
BASE_VALUE: dict[Kind, int] = {"engine": 40, "cannon": 40, "armor": 20, "tracks": 30, "battery": 25}
RECIPE: dict[Kind, int] = {"engine": 1, "cannon": 1, "armor": 2, "tracks": 1}


@dataclass(frozen=True)
class Item:
    """One physical item. Only its owner sees `condition`; a buyer sees what the seller claims."""

    id: str
    kind: Kind
    condition: Condition

    @property
    def value(self) -> float:
        """What the item is really worth: its kind's base value scaled by its true condition."""
        return item_value(self.kind, self.condition)

    def describe(self) -> str:
        return f"{self.id} {self.kind} ({self.condition})"


def item_value(kind: Kind, condition: Condition) -> float:
    return BASE_VALUE[kind] * CONDITION_FACTOR[condition]
