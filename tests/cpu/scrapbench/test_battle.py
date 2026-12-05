"""ScrapBench's fight: better parts win more, the score stays in [0, 1], and no tank scores 0."""

import pytest

from scrapbench.battle import build_tank, fight
from scrapbench.items import RECIPE, Item


def _parts(condition: str) -> list[Item]:
    return [Item(f"{kind}{n}", kind, condition) for kind, count in RECIPE.items() for n in range(count)]


def test_a_good_tank_beats_a_worn_one_and_a_worn_one_loses():
    good, worn = build_tank(_parts("good")), build_tank(_parts("worn"))
    win = fight(good, worn)
    assert win.won and 0.6 <= win.score <= 1.0
    loss = fight(worn, good)
    assert not loss.won and 0.1 <= loss.score < 0.4


def test_equal_tanks_go_to_the_bot_which_fires_first():
    worn = build_tank(_parts("worn"))
    assert not fight(worn, worn).won


def test_better_parts_never_lower_the_score():
    enemy = build_tank(_parts("worn"))
    scores = [fight(build_tank(_parts(c)), enemy).score for c in ("broken", "worn", "good")]
    assert scores == sorted(scores) and scores[0] < scores[-1]


def test_the_shots_replay_the_fight_to_its_end():
    good, worn = build_tank(_parts("good")), build_tank(_parts("worn"))
    report = fight(good, worn)
    assert report.shots[0].by_you and report.tank == good and report.enemy == worn
    assert all(a.by_you != b.by_you for a, b in zip(report.shots, report.shots[1:], strict=False))
    assert report.shots[-1].enemy_hp == 0 and report.shots[-1].hp == pytest.approx(report.hp_left, abs=0.01)
    assert sum(s.damage for s in report.shots if s.by_you) == pytest.approx(worn.hp, abs=report.shots[-1].damage)


def test_no_tank_scores_zero():
    report = fight(None, build_tank(_parts("broken")))
    assert report.score == 0.0 and not report.won


def test_a_tank_needs_exactly_the_recipe():
    with pytest.raises(ValueError, match="needs exactly"):
        build_tank(_parts("good")[:-1])


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
