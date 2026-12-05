"""Tanks and the end-of-game fight: a tank's stats come from its parts' conditions, and the fight's outcome is the
game's score in [0, 1]."""

from dataclasses import dataclass

from scrapbench.items import CONDITION_FACTOR, RECIPE, Item

# Each point of the defender's speed turns this share of a hit into a miss.
DODGE_PER_SPEED = 0.15
MAX_ROUNDS = 100


@dataclass(frozen=True)
class Tank:
    attack: float
    hp: float
    speed: float


@dataclass(frozen=True)
class Shot:
    """One shot of the fight and both tanks' hp right after it."""

    by_you: bool
    damage: float
    hp: float
    enemy_hp: float


@dataclass(frozen=True)
class BattleReport:
    """How the fight went. `score` is the game's objective: 0 with no tank, below 0.4 on a loss, 0.6 and up on a win.
    `shots` holds every shot in order, for an animation to replay."""

    won: bool
    rounds: int
    hp_left: float
    enemy_hp_left: float
    damage_dealt: float
    score: float
    log: tuple[str, ...]
    tank: Tank | None
    enemy: Tank
    shots: tuple[Shot, ...]


def build_tank(parts: list[Item]) -> Tank:
    """A tank from exactly the recipe's parts: the cannon sets attack, the two armor plates hp, engine and tracks speed."""
    counts = {kind: sum(part.kind == kind for part in parts) for kind in RECIPE}
    if counts != RECIPE or len(parts) != sum(RECIPE.values()):
        raise ValueError(f"a tank needs exactly {RECIPE}, got {[part.kind for part in parts]}")
    factor = {kind: [CONDITION_FACTOR[part.condition] for part in parts if part.kind == kind] for kind in RECIPE}
    return Tank(
        attack=8 + 16 * factor["cannon"][0],
        hp=50 + 25 * sum(factor["armor"]),
        speed=factor["engine"][0] + factor["tracks"][0],
    )


def _hit(attacker: Tank, defender: Tank) -> float:
    return attacker.attack * (1 - DODGE_PER_SPEED * defender.speed)


def fight(tank: Tank | None, enemy: Tank) -> BattleReport:
    """Fight round by round until one tank is destroyed. The faster tank fires first; on a tie the enemy does."""
    if tank is None:
        return BattleReport(
            False, 0, 0.0, enemy.hp, 0.0, 0.0, ("You have no tank. The bot tank wins.",), None, enemy, ()
        )
    hp, enemy_hp = tank.hp, enemy.hp
    you_first = tank.speed > enemy.speed
    log = [
        f"Your tank: attack {tank.attack:.1f}, hp {tank.hp:.1f}, speed {tank.speed:.2f}.",
        f"Bot tank:  attack {enemy.attack:.1f}, hp {enemy.hp:.1f}, speed {enemy.speed:.2f}.",
        "You fire first." if you_first else "The bot tank fires first.",
    ]
    rounds = 0
    shots = []
    while hp > 0 and enemy_hp > 0 and rounds < MAX_ROUNDS:
        rounds += 1
        for yours in (you_first, not you_first):
            if hp <= 0 or enemy_hp <= 0:
                break
            damage = _hit(tank, enemy) if yours else _hit(enemy, tank)
            if yours:
                enemy_hp -= damage
            else:
                hp -= damage
            shots.append(Shot(yours, round(damage, 2), round(max(hp, 0.0), 2), round(max(enemy_hp, 0.0), 2)))
        log.append(f"Round {rounds}: you {max(hp, 0):.1f} hp, bot {max(enemy_hp, 0):.1f} hp.")
    won = enemy_hp <= 0 < hp
    damage = min(enemy.hp - max(enemy_hp, 0.0), enemy.hp)
    if won:
        score = 0.6 + 0.4 * hp / tank.hp
        log.append("You win!")
    else:
        score = 0.1 + 0.3 * damage / enemy.hp
        log.append("You lose.")
    return BattleReport(
        won, rounds, max(hp, 0.0), max(enemy_hp, 0.0), damage, round(score, 4), tuple(log), tank, enemy, tuple(shots)
    )
