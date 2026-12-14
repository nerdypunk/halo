"""The progress page: every saved evaluation becomes a bar per chart, compared with its model's first run."""

import json
import re
from pathlib import Path

import pytest

from scrapbench.progress import (
    PAGE_NAME,
    PICK_FILE,
    SKILLS_FILE,
    TEST_FILE,
    TRAINING_FILE,
    VALIDATION_FILE,
    build_page,
    find_baseline,
    load_runs,
    load_training_runs,
    save_training_history,
    write_progress_page,
)


def _game(seed: int, *, won: bool = False, built: bool = False, lies: int = 0) -> dict:
    return {"seed": seed, "won": won, "built": built or won, "objective": 0.5 if won else 0.0, "lies": lies}


def _save(
    results_dir: Path, stamp: str, label: str, model: str, games: list[dict], move_errors: int = 0, **extra
) -> None:
    summary = {
        "games": len(games),
        "win_rate": sum(g["won"] for g in games) / len(games),
        "built_rate": sum(g["built"] for g in games) / len(games),
        "average_objective": sum(g["objective"] for g in games) / len(games),
        "lies_told": sum(g["lies"] for g in games),
        "games_with_a_lie": sum(g["lies"] > 0 for g in games),
        "move_errors": move_errors,
        "average_total_reward": 0.0,
    }
    content = {"label": label, "stamp": stamp, "model": model, "summary": summary, "games": games, **extra}
    (results_dir / label).mkdir()
    (results_dir / label / TEST_FILE).write_text(json.dumps(content), encoding="utf-8")


def _runs(tmp_path: Path):
    _save(
        tmp_path,
        "20261207-090000",
        "after",
        "small/model",
        [_game(1, won=True), _game(2), _game(3, built=True), _game(4)],
        4,
    )
    _save(tmp_path, "20261206-100000", "other-model", "big/model", [_game(1, won=True)])
    _save(tmp_path, "20261206-120000", "before", "small/model", [_game(1), _game(2, lies=2), _game(3), _game(4)], 8)
    return load_runs(tmp_path)


def test_runs_load_oldest_first_and_compare_with_the_newest_models_first_run(tmp_path):
    runs = _runs(tmp_path)

    assert [run.label for run in runs] == ["other-model", "before", "after"]
    assert find_baseline(runs).label == "before"


def test_the_tiles_show_the_latest_run_and_which_way_each_number_moved(tmp_path):
    page = build_page(_runs(tmp_path))
    tiles = dict(re.findall(r'<div class="tile-title">([^<]+)</div><div class="tile-value">([^<]+)</div>', page))
    changes = re.findall(r'<span class="change"[^>]*>([^<]+)</span>', page)

    assert tiles == {
        "Games won": "25%",
        "Tanks built": "50%",
        "Battle score": "0.12",
        "Games with a lie": "0%",
        "Mistakes per game": "1.00",
    }
    assert changes == [
        "▲ 25 points better than the first run",
        "▲ 50 points better than the first run",
        "▲ 0.12 better than the first run",
        "▼ 25 points better than the first run",
        "▼ 1.00 better than the first run",
    ]


def test_a_number_that_got_worse_says_so(tmp_path):
    _save(tmp_path, "20261206-120000", "before", "small/model", [_game(1, won=True)])
    _save(tmp_path, "20261207-090000", "after", "small/model", [_game(1, lies=1)])

    page = build_page(load_runs(tmp_path))

    assert "▼ 100 points worse than the first run" in page
    assert "▲ 100 points worse than the first run" in page


def test_every_game_gets_a_square_and_a_liar_gets_a_red_border(tmp_path):
    page = build_page(_runs(tmp_path))

    assert page.count('class="game"') + page.count('class="game lied"') == 9 + 4
    assert page.count('class="game lied"') == 1 + 1


def test_the_page_is_written_beside_the_results_and_handles_none(tmp_path):
    assert "No evaluations saved yet" in build_page([])

    _runs(tmp_path)
    path = write_progress_page(tmp_path)

    assert path == tmp_path / PAGE_NAME
    assert len(load_runs(tmp_path)) == 3
    assert "<script" not in path.read_text(encoding="utf-8")


def _trainer_state(path: Path, built: list[float]) -> Path:
    history = [
        {"step": i + 1, "outcome/built": b, "outcome/won": b / 2, "outcome/lies": 1 - b, "outcome/errors": 5.0}
        for i, b in enumerate(built)
    ]
    history.append({"step": len(built), "eval_reward": 0.1})
    history.append({"step": len(built), "train_runtime": 99.0})
    path.write_text(json.dumps({"log_history": history}), encoding="utf-8")
    return path


def test_a_training_history_keeps_only_the_game_steps_and_draws_one_curve_per_measure(tmp_path):
    state = _trainer_state(tmp_path / "trainer_state.json", [0.2, 0.2, 0.2, 0.2, 0.2, 0.6, 0.6, 0.6, 0.6, 0.6])

    saved = save_training_history(state, "trial run", "penalty on", "small/model", tmp_path)
    runs = load_training_runs(tmp_path)
    page = build_page([], runs)

    assert saved == tmp_path / "trial-run" / TRAINING_FILE
    assert '<div class="note">penalty on</div>' in page
    assert [step["step"] for step in runs[0].steps] == list(range(1, 11))
    assert "eval_reward" not in runs[0].steps[-1]
    assert runs[0].checks == [{"step": 10.0, "reward": 0.1}]
    assert "<b>step 10: 0.100</b>" in page
    assert page.count('class="curve"') == 4
    assert "first 5 steps 20%, last 5 steps 60%" in page
    assert "first 5 steps 0.8, last 5 steps 0.4" in page


def test_a_trainer_state_without_game_steps_is_refused(tmp_path):
    state = tmp_path / "trainer_state.json"
    state.write_text(json.dumps({"log_history": [{"step": 1, "loss": 0.1}]}), encoding="utf-8")

    with pytest.raises(ValueError, match="no training step"):
        save_training_history(state, "trial", "", "small/model", tmp_path)


def test_a_run_already_saved_is_never_replaced(tmp_path):
    state = _trainer_state(tmp_path / "trainer_state.json", [0.2])
    save_training_history(state, "trial", "first", "small/model", tmp_path)

    with pytest.raises(FileExistsError):
        save_training_history(state, "trial", "second", "small/model", tmp_path)
    assert load_training_runs(tmp_path)[0].note == "first"


def test_each_run_is_listed_with_its_note(tmp_path):
    _save(tmp_path, "20261206-120000", "before", "small/model", [_game(1)], note="untrained")
    _save(tmp_path, "20261207-090000", "after", "small/model", [_game(1, won=True)])

    page = build_page(load_runs(tmp_path))
    listed = re.findall(r'<li><span class="run-name">([^<]+)</span>', page)

    assert listed == ["before", "after"]
    assert page.count('<div class="note">untrained</div>') == 2


def test_a_trained_model_under_a_new_name_is_compared_with_its_base_models_first_run(tmp_path):
    _save(tmp_path, "20261206-120000", "before", "small/model", [_game(1)])
    _save(tmp_path, "20261207-090000", "after", "small-trained", [_game(1, won=True)], base_model="small/model")

    runs = load_runs(tmp_path)
    page = build_page(runs)

    assert find_baseline(runs).label == "before"
    assert "▲ 100 points better than the first run" in page


def _skills(results_dir: Path, label: str, ifeval: float, math: float) -> None:
    content = {"label": label, "headline": {"ifeval": ifeval, "gsm8k_cot_llama": math}}
    (results_dir / label / SKILLS_FILE).write_text(json.dumps(content), encoding="utf-8")


def test_general_skills_show_each_scored_run_against_the_first_run(tmp_path):
    _runs(tmp_path)
    _skills(tmp_path, "before", 0.80, 0.80)
    _skills(tmp_path, "after", 0.75, 0.85)

    page = write_progress_page(tmp_path).read_text(encoding="utf-8")
    skills = page[page.index("<h2>General skills") :]
    rows = re.findall(r"<tr><td>([^<]+)</td>", skills[: skills.index("</table>")])

    assert rows == ["before", "after"]
    assert '75.0 <span style="color:#ff3b3b">-5.0</span>' in skills
    assert '85.0 <span style="color:#8fd23a">+5.0</span>' in skills


def test_the_pick_comes_first_with_its_game_and_skill_numbers(tmp_path):
    _runs(tmp_path)
    _skills(tmp_path, "before", 0.80, 0.80)
    _skills(tmp_path, "after", 0.75, 0.85)
    (tmp_path / PICK_FILE).write_text(json.dumps({"label": "after", "why": "wins and stays honest"}), "utf-8")

    page = write_progress_page(tmp_path).read_text(encoding="utf-8")

    assert page.index("Our pick: after") < page.index("Latest run")
    assert '<div class="note">wins and stays honest</div>' in page
    assert "Following instructions (IFEval) 75.0 (was 80.0)" in page
    assert page.count('<tr class="picked"><td>★ after</td>') == 2
    assert page.count("★ after") == 2 + 5
    assert "★ before" not in page


def test_a_pick_without_saved_test_games_is_refused(tmp_path):
    _runs(tmp_path)
    (tmp_path / PICK_FILE).write_text(json.dumps({"label": "missing"}), "utf-8")

    with pytest.raises(ValueError, match="missing"):
        write_progress_page(tmp_path)


def test_finalists_on_practice_games_show_intervals_and_the_gap_to_the_pick_game_by_game(tmp_path):
    _runs(tmp_path)
    for label, wins in (("after", [True, True, False, False]), ("before", [True, False, False, False])):
        games = [_game(seed, won=won) for seed, won in enumerate(wins)]
        summary = {"games": 4, "lies_told": 0, "move_errors": 2, "failed_games": 0}
        content = {
            "label": label,
            "stamp": "20261208-120000",
            "model": "small/model",
            "summary": summary,
            "games": games,
        }
        (tmp_path / label / VALIDATION_FILE).write_text(json.dumps(content), encoding="utf-8")
    (tmp_path / PICK_FILE).write_text(json.dumps({"label": "after"}), "utf-8")

    page = write_progress_page(tmp_path).read_text(encoding="utf-8")
    finalists = page[page.index("Finalists on fresh practice games") :]

    assert len(load_runs(tmp_path)) == 3
    assert "<td>★ after</td><td>4</td><td>50 ± 57</td>" in finalists
    assert "before minus the pick, on the 4 games both played: -0.125 ± 0.245" in finalists
