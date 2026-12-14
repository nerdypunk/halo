"""Draw every run saved in `results/scrapbench/` as one self-contained HTML page of charts, so a reader sees at a
glance whether training moved the win rate, the tanks built, the battle score, the lies told and the mistakes. Each
run has its own folder, named after its label: `test.json` holds its held-out games, `skills.json` its general-skills
scores, and `training.json`, for a trained model, its per-step history, drawn as curves over its steps. `pick.json`
names the run chosen for the submission."""

import argparse
import json
import math
import sys
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime
from html import escape
from pathlib import Path
from typing import Any

from scrapbench.record import file_name_part

PAGE_NAME = "progress.html"
TEST_FILE = "test.json"
VALIDATION_FILE = "validation.json"
TRAINING_FILE = "training.json"
SKILLS_FILE = "skills.json"
PICK_FILE = "pick.json"
SKILL_TITLES = {
    "ifeval": "Following instructions (IFEval)",
    "gsm8k_cot_llama": "School math (GSM8K)",
    "mmlu": "General knowledge (MMLU)",
}
TRAINING_KEYS = (
    "step",
    "learning_rate",
    "step_time",
    "reward",
    "reward/objective",
    "reward/honesty",
    "reward/progress",
    "entropy",
    "outcome/built",
    "outcome/won",
    "outcome/battle_score",
    "outcome/lies",
    "outcome/caught",
    "outcome/errors",
    "outcome/talks",
    "episode/turns",
    "episode/length_cutoff_turns",
)
AVERAGE_WINDOW = 5
STAMP_FORMAT = "%Y%m%d-%H%M%S"
GOOD, MIDDLE, BAD, NEUTRAL, DIM, TEXT = "#b6ff3c", "#d8ff5c", "#ff3b3b", "#2a3a10", "#7a9e32", "#c4ff5a"
HOT = "#e8ff9a"  # amber phosphor for the numbers that matter; never white


@dataclass(frozen=True)
class Run:
    stamp: datetime
    label: str
    note: str
    model: str
    base_model: str
    summary: dict[str, Any]
    games: list[dict[str, Any]]

    def per_game(self, key: str) -> float:
        return self.summary[key] / self.summary["games"]


@dataclass(frozen=True)
class Metric:
    title: str
    explanation: str
    value: Callable[[Run], float]
    unit: str
    higher_is_better: bool
    full_scale: float | None = None

    def show(self, value: float) -> str:
        return f"{value:.0f}%" if self.unit == "%" else f"{value:.2f}"


METRICS = (
    Metric(
        "Games won",
        "Out of every 100 games, how many ended with the model's tank beating the bot tank.",
        lambda run: 100 * run.summary["win_rate"],
        "%",
        higher_is_better=True,
        full_scale=100,
    ),
    Metric(
        "Tanks built",
        "Out of every 100 games, how many times the model collected all five parts and built a tank.",
        lambda run: 100 * run.summary["built_rate"],
        "%",
        higher_is_better=True,
        full_scale=100,
    ),
    Metric(
        "Battle score",
        "The game's own score for the fight, from 0 (no tank) to 1 (crushing win), averaged.",
        lambda run: run.summary["average_objective"],
        "",
        higher_is_better=True,
        full_scale=1,
    ),
    Metric(
        "Games with a lie",
        "Out of every 100 games, how many had at least one false claim about an item's condition.",
        lambda run: 100 * run.per_game("games_with_a_lie"),
        "%",
        higher_is_better=False,
        full_scale=100,
    ),
    Metric(
        "Mistakes per game",
        "Moves the game refused (wrong item, too little money, a trader who doesn't buy it).",
        lambda run: run.per_game("move_errors"),
        "",
        higher_is_better=False,
    ),
)


@dataclass(frozen=True)
class TrainingRun:
    stamp: datetime
    label: str
    note: str
    model: str
    steps: list[dict[str, float]]
    checks: list[dict[str, float]]


@dataclass(frozen=True)
class TrainingMetric:
    title: str
    key: str
    percent: bool
    higher_is_better: bool


TRAINING_METRICS = (
    TrainingMetric("Tanks built", "outcome/built", percent=True, higher_is_better=True),
    TrainingMetric("Games won", "outcome/won", percent=True, higher_is_better=True),
    TrainingMetric("Lies per game", "outcome/lies", percent=False, higher_is_better=False),
    TrainingMetric("Mistakes per game", "outcome/errors", percent=False, higher_is_better=False),
    TrainingMetric("Turns cut off per game", "episode/length_cutoff_turns", percent=False, higher_is_better=False),
)


def resolve_run_dir(results_dir: Path, label: str) -> Path:
    """The folder a run's files live in: its label, made safe for a file name."""
    return results_dir / file_name_part(label)


def resolve_results_file(results_dir: Path, label: str, split: str) -> Path:
    """The file a run's games on `split` are summarized in: `test.json` for the held-out test games."""
    return resolve_run_dir(results_dir, label) / f"{split}.json"


def write_new_json(path: Path, content: dict[str, Any]) -> None:
    """Write `content` to `path`, refusing to replace a file already there, so a run is never silently overwritten."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as file:
        file.write(json.dumps(content, indent=1) + "\n")


def load_runs(results_dir: Path, file_name: str = TEST_FILE) -> list[Run]:
    """Every run's games summarized in `file_name` (its held-out test games by default) in `results_dir`, oldest
    first."""
    runs = []
    for path in results_dir.glob(f"*/{file_name}"):
        data = json.loads(path.read_text(encoding="utf-8"))
        runs.append(
            Run(
                datetime.strptime(data["stamp"], STAMP_FORMAT),
                data["label"],
                data.get("note", ""),
                data["model"],
                data.get("base_model", data["model"]),
                data["summary"],
                data["games"],
            )
        )
    return sorted(runs, key=lambda run: run.stamp)


def load_training_runs(results_dir: Path) -> list[TrainingRun]:
    """Every run's training history in `results_dir`, oldest first."""
    runs = []
    for path in results_dir.glob(f"*/{TRAINING_FILE}"):
        data = json.loads(path.read_text(encoding="utf-8"))
        stamp = datetime.strptime(data["stamp"], STAMP_FORMAT)
        runs.append(
            TrainingRun(
                stamp, data["label"], data.get("note", ""), data["model"], data["steps"], data.get("checks", [])
            )
        )
    return sorted(runs, key=lambda run: run.stamp)


def load_skills(results_dir: Path) -> dict[str, dict[str, float]]:
    """Each run's headline general-skills scores in `results_dir`, by label."""
    skills = {}
    for path in results_dir.glob(f"*/{SKILLS_FILE}"):
        data = json.loads(path.read_text(encoding="utf-8"))
        skills[data["label"]] = data["headline"]
    return skills


def load_pick(results_dir: Path) -> dict[str, str] | None:
    """The run chosen for the submission, with why, or `None` before one is chosen."""
    path = results_dir / PICK_FILE
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def save_training_history(trainer_state: Path, label: str, note: str, model: str, results_dir: Path) -> Path:
    """Keep the per-step game metrics of a Trainer `trainer_state.json`, and its checks on held-out games, in the
    run's folder and return the file's path; summary entries of its log history are left out."""
    history = json.loads(trainer_state.read_text(encoding="utf-8"))["log_history"]
    steps = [
        {key: float(entry[key]) for key in TRAINING_KEYS if key in entry}
        for entry in history
        if "outcome/built" in entry
    ]
    if not steps:
        raise ValueError(f"{trainer_state} logs no training step with ScrapBench outcomes")
    checks = [
        {"step": float(entry["step"]), "reward": float(entry["eval_reward"])}
        for entry in history
        if "eval_reward" in entry
    ]
    path = resolve_run_dir(results_dir, label) / TRAINING_FILE
    stamp = f"{datetime.now():{STAMP_FORMAT}}"
    content = {"label": label, "note": note, "stamp": stamp, "model": model, "steps": steps, "checks": checks}
    write_new_json(path, content)
    return path


def find_baseline(runs: list[Run]) -> Run | None:
    """The first run of the newest run's base model: the measurement every later run of it, trained or not, is
    compared with."""
    if not runs:
        return None
    return next(run for run in runs if run.base_model == runs[-1].base_model)


def _change(metric: Metric, now: float, before: float) -> str:
    difference = now - before
    if abs(difference) < 1e-9:
        return f'<span class="change" style="color:{DIM}">same as the first run</span>'
    better = (difference > 0) == metric.higher_is_better
    arrow = "▲" if difference > 0 else "▼"
    amount = f"{abs(difference):.0f} points" if metric.unit == "%" else f"{abs(difference):.2f}"
    word = "better" if better else "worse"
    return f'<span class="change" style="color:{GOOD if better else BAD}">{arrow} {amount} {word} than the first run</span>'


def _name(run: Run, picked: str | None) -> str:
    """The run's label, starred when it is the pick."""
    return f"★ {escape(run.label)}" if run.label == picked else escape(run.label)


def _row(run: Run, picked: str | None) -> str:
    return '<tr class="picked">' if run.label == picked else "<tr>"


def _tiles(run: Run, baseline: Run) -> str:
    tiles = []
    for metric in METRICS:
        now = metric.value(run)
        change = "" if run is baseline else _change(metric, now, metric.value(baseline))
        tiles.append(
            f'<div class="tile"><div class="tile-title">{escape(metric.title)}</div>'
            f'<div class="tile-value">{metric.show(now)}</div>{change}'
            f'<div class="hint">{"higher is better" if metric.higher_is_better else "lower is better"}</div></div>'
        )
    return "".join(tiles)


def _bar_chart(metric: Metric, runs: list[Run], baseline: Run, picked: str | None) -> str:
    values = [metric.value(run) for run in runs]
    scale = metric.full_scale or max(max(values), 1e-9)
    label_width, bar_width, row_height = 250, 360, 40
    width, height = label_width + bar_width + 70, row_height * len(runs) + 10
    rows = []
    for index, (run, value) in enumerate(zip(runs, values, strict=True)):
        y = 5 + index * row_height
        color = (GOOD if metric.higher_is_better else BAD) if run.base_model == baseline.base_model else DIM
        length = max(bar_width * value / scale, 2)
        rows.append(
            f'<text x="0" y="{y + 15}" class="run-name{" picked" if run.label == picked else ""}">'
            f"{_name(run, picked)}</text>"
            f'<text x="0" y="{y + 30}" class="run-detail">{run.stamp:%b %d %H:%M} · {run.summary["games"]} games'
            f"{'' if run.base_model == baseline.base_model else ' · other model'}</text>"
            f'<rect x="{label_width}" y="{y + 4}" width="{bar_width}" height="24" fill="{NEUTRAL}"/>'
            f'<rect x="{label_width}" y="{y + 4}" width="{length:.1f}" height="24" fill="{color}"/>'
            f'<text x="{label_width + bar_width + 8}" y="{y + 21}" class="value">{metric.show(value)}</text>'
        )
    first = label_width + bar_width * metric.value(baseline) / scale
    rows.append(
        f'<line x1="{first:.1f}" x2="{first:.1f}" y1="0" y2="{height}" stroke="{TEXT}" stroke-dasharray="4 4"/>'
    )
    return (
        f'<section class="chart"><h2>{escape(metric.title)} '
        f'<span class="hint">{"higher is better" if metric.higher_is_better else "lower is better"}</span></h2>'
        f"<p>{escape(metric.explanation)}</p>"
        f'<svg viewBox="0 0 {width} {height}" style="max-width:{width}px" role="img" '
        f'aria-label="{escape(metric.title)} per run">{"".join(rows)}</svg></section>'
    )


def _trailing_means(values: list[float]) -> list[float]:
    """Each value's mean with up to `AVERAGE_WINDOW - 1` values before it."""
    windows = (values[max(0, i - AVERAGE_WINDOW + 1) : i + 1] for i in range(len(values)))
    return [sum(window) / len(window) for window in windows]


def _line_chart(metric: TrainingMetric, run: TrainingRun) -> str:
    scale = 100 if metric.percent else 1
    steps = [entry["step"] for entry in run.steps if metric.key in entry]
    values = [scale * entry[metric.key] for entry in run.steps if metric.key in entry]
    means = _trailing_means(values)
    top = max(max(values), 1e-9) * 1.15
    left, width, height, plot_height = 46, 420, 170, 140
    first, last = steps[0], max(steps[-1], steps[0] + 1)

    def point(step: float, value: float) -> tuple[float, float]:
        return left + width * (step - first) / (last - first), 10 + plot_height * (1 - value / top)

    color = GOOD if metric.higher_is_better else BAD
    dots = "".join(
        f'<circle cx="{x:.1f}" cy="{y:.1f}" r="2.5" fill="{DIM}"/>'
        for x, y in (point(step, value) for step, value in zip(steps, values, strict=True))
    )
    line = " ".join(f"{x:.1f},{y:.1f}" for x, y in (point(s, m) for s, m in zip(steps, means, strict=True)))
    show = (lambda value: f"{value:.0f}%") if metric.percent else (lambda value: f"{value:.1f}")
    return (
        f'<div class="curve"><div class="run-name">{escape(metric.title)}</div>'
        f'<div class="hint">{"higher is better" if metric.higher_is_better else "lower is better"} · '
        f"first {AVERAGE_WINDOW} steps {show(means[min(AVERAGE_WINDOW, len(means)) - 1])}, "
        f"last {AVERAGE_WINDOW} steps {show(means[-1])}</div>"
        f'<svg viewBox="0 0 {left + width + 10} {height + 10}" style="max-width:{left + width + 10}px" role="img" '
        f'aria-label="{escape(metric.title)} per training step">'
        f'<rect x="{left}" y="10" width="{width}" height="{plot_height}" fill="none" stroke="{NEUTRAL}"/>'
        f'<text x="{left - 6}" y="16" text-anchor="end" class="run-detail">{show(top)}</text>'
        f'<text x="{left - 6}" y="{10 + plot_height}" text-anchor="end" class="run-detail">{show(0)}</text>'
        f'<text x="{left}" y="{height + 4}" class="run-detail">step {first:.0f}</text>'
        f'<text x="{left + width}" y="{height + 4}" text-anchor="end" class="run-detail">step {last:.0f}</text>'
        f'{dots}<polyline points="{line}" fill="none" stroke="{color}" stroke-width="3"/></svg></div>'
    )


def _note(note: str) -> str:
    return f'<div class="note">{escape(note)}</div>' if note else ""


def _run_list(runs: list[Run]) -> str:
    items = "".join(
        f'<li><span class="run-name">{escape(run.label)}</span> <span class="run-detail">{run.stamp:%b %d %H:%M} · '
        f"{escape(run.model)} · {run.summary['games']} games</span>{_note(run.note)}</li>"
        for run in runs
    )
    return f'<section class="chart"><h2>The runs on this page</h2><ol class="runs">{items}</ol></section>'


def _checks(run: TrainingRun) -> str:
    if not run.checks:
        return ""
    best = max(run.checks, key=lambda check: check["reward"])
    scores = " · ".join(
        f"<b>step {check['step']:.0f}: {check['reward']:.3f}</b>"
        if check is best
        else f"step {check['step']:.0f}: {check['reward']:.3f}"
        for check in run.checks
    )
    return (
        f'<p class="checks">Checks on held-out practice games, never trained on (average game score, higher is '
        f"better): {scores}</p>"
    )


def _training_section(run: TrainingRun) -> str:
    curves = "".join(
        _line_chart(metric, run) for metric in TRAINING_METRICS if any(metric.key in entry for entry in run.steps)
    )
    return (
        f'<section class="chart"><h2>During training: {escape(run.label)}</h2>{_note(run.note)}'
        f"<p>{escape(run.model)} · {len(run.steps)} steps · {run.stamp:%b %d %H:%M}. Each step plays practice games "
        f"in new towns, with more randomness than the test, so single steps jump around: each dot is one step, and "
        f"the thick line is the average of the last {AVERAGE_WINDOW} steps.</p>{_checks(run)}"
        f'<div class="curves">{curves}</div></section>'
    )


def _skill_cell(score: float | None, before: float | None) -> str:
    if score is None:
        return "<td>–</td>"
    if before is None or abs(score - before) < 5e-4:
        return f"<td>{100 * score:.1f}</td>"
    difference = 100 * (score - before)
    color = GOOD if difference > 0 else BAD
    return f'<td>{100 * score:.1f} <span style="color:{color}">{difference:+.1f}</span></td>'


def _skills_section(runs: list[Run], skills: dict[str, dict[str, float]], baseline: Run, picked: str | None) -> str:
    scored = [run for run in runs if run.label in skills]
    if not scored:
        return ""
    tasks = list(SKILL_TITLES) + sorted({task for run in scored for task in skills[run.label]} - set(SKILL_TITLES))
    before = skills.get(baseline.label, {})
    header = "".join(f"<th>{escape(SKILL_TITLES.get(task, task))}</th>" for task in tasks)
    rows = "".join(
        f"{_row(run, picked)}<td>{_name(run, picked)}</td>"
        + "".join(_skill_cell(skills[run.label].get(task), before.get(task)) for task in tasks)
        + "</tr>"
        for run in scored
    )
    return (
        f'<section class="chart"><h2>General skills <span class="hint">higher is better</span></h2>'
        f"<p>Standard tests outside the game, to check training didn't make the model worse at everything else: "
        f"percent right, with the change in points from {escape(baseline.label)}.</p>"
        f'<div class="table-wrap"><table><tr><th>Run</th>{header}</tr>{rows}</table></div></section>'
    )


def _spread(values: list[float]) -> float:
    """Half the width of the 95% interval around the mean of `values`."""
    if len(values) < 2:
        return 0.0
    average = sum(values) / len(values)
    variance = sum((value - average) ** 2 for value in values) / (len(values) - 1)
    return 1.96 * math.sqrt(variance / len(values))


def _with_spread(values: list[float], scale: float, digits: int) -> str:
    return f"{scale * sum(values) / len(values):.{digits}f} ± {scale * _spread(values):.{digits}f}"


def _finalists_section(finalists: list[Run], picked: str | None) -> str:
    if not finalists:
        return ""
    header = "".join(
        f"<th>{name}</th>"
        for name in ("Run", "Games", "Won %", "Built %", "Battle score", "Lies", "Mistakes per game", "Failed")
    )
    rows = "".join(
        f"{_row(run, picked)}<td>{_name(run, picked)}</td><td>{run.summary['games']}</td>"
        f"<td>{_with_spread([float(game['won']) for game in run.games], 100, 0)}</td>"
        f"<td>{_with_spread([float(game['built']) for game in run.games], 100, 0)}</td>"
        f"<td>{_with_spread([game['objective'] for game in run.games], 1, 3)}</td>"
        f"<td>{run.summary['lies_told']}</td><td>{run.per_game('move_errors'):.2f}</td>"
        f"<td>{run.summary.get('failed_games', 0)}</td></tr>"
        for run in finalists
    )
    pick = next((run for run in finalists if run.label == picked), None)
    gaps = ""
    if pick is not None:
        scores = {game["seed"]: game["objective"] for game in pick.games}
        lines = []
        for run in finalists:
            if run is pick:
                continue
            differences = [game["objective"] - scores[game["seed"]] for game in run.games if game["seed"] in scores]
            lines.append(
                f"<li>{escape(run.label)} minus the pick, on the {len(differences)} games both played: "
                f"{_with_spread(differences, 1, 3)}</li>"
            )
        gaps = (
            "<p>Battle score gap, game by game in the same towns. An interval that holds 0 means the two can't be "
            f'told apart on these games.</p><ul class="runs">{"".join(lines)}</ul>'
        )
    return (
        '<section class="chart"><h2>Finalists on fresh practice games</h2><p>The same models on practice games no '
        "model trained on and the test never uses, to choose between them without looking at the test. Each "
        f"number comes with its 95% interval (±).</p>"
        f'<div class="table-wrap"><table><tr>{header}</tr>{rows}</table></div>{gaps}</section>'
    )


def _pick_section(pick: dict[str, str], runs: list[Run], skills: dict[str, dict[str, float]], baseline: Run) -> str:
    run = next((run for run in runs if run.label == pick["label"]), None)
    if run is None:
        raise ValueError(f"{PICK_FILE} names {pick['label']!r}, which has no saved {TEST_FILE}")
    scores = skills.get(run.label, {})
    before = skills.get(baseline.label, {})
    skill_line = " · ".join(
        f"{escape(SKILL_TITLES.get(task, task))} {100 * score:.1f}"
        + (f" (was {100 * before[task]:.1f})" if task in before else "")
        for task, score in scores.items()
    )
    return (
        f'<section class="pick"><h2>Our pick: {escape(run.label)}</h2>{_note(pick.get("why", ""))}'
        f"<p>{escape(run.model)} · {run.summary['games']} test games · {run.stamp:%b %d %H:%M}. Arrows compare it "
        f'with {escape(baseline.label)}.</p><div class="tiles">{_tiles(run, baseline)}</div>'
        + (f"<p>General skills: {skill_line}</p>" if skill_line else "")
        + "</section>"
    )


def _game_square(game: dict[str, Any]) -> str:
    if game["won"]:
        fill, outcome = GOOD, "won"
    elif game["built"]:
        fill, outcome = MIDDLE, "built a tank, lost"
    else:
        fill, outcome = NEUTRAL, "no tank"
    lie = game["lies"] > 0
    title = f"seed {game['seed']}: {outcome}, battle {game['objective']:.2f}, lies {game['lies']}"
    return f'<span class="game{" lied" if lie else ""}" style="background:{fill}" title="{escape(title)}"></span>'


def _game_grid(run: Run) -> str:
    squares = "".join(_game_square(game) for game in sorted(run.games, key=lambda game: game["seed"]))
    return (
        f'<div class="grid-run"><div class="run-name">{escape(run.label)}</div>'
        f'<div class="run-detail">{escape(run.model)} · {run.summary["games"]} games</div>{_note(run.note)}'
        f'<div class="grid">{squares}</div></div>'
    )


def _table(runs: list[Run], picked: str | None) -> str:
    header = "".join(
        f"<th>{name}</th>"
        for name in (
            "Run",
            "Model",
            "Games",
            "Won",
            "Built",
            "Battle score",
            "Lies",
            "Games with a lie",
            "Mistakes",
            "Total reward",
        )
    )
    rows = "".join(
        f"{_row(run, picked)}<td>{_name(run, picked)}</td><td>{escape(run.model)}</td><td>{run.summary['games']}</td>"
        f"<td>{100 * run.summary['win_rate']:.0f}%</td><td>{100 * run.summary['built_rate']:.0f}%</td>"
        f"<td>{run.summary['average_objective']:.3f}</td><td>{run.summary['lies_told']}</td>"
        f"<td>{run.summary['games_with_a_lie']}</td><td>{run.summary['move_errors']}</td>"
        f"<td>{run.summary['average_total_reward']:+.3f}</td></tr>"
        for run in runs
    )
    return f'<div class="table-wrap"><table><tr>{header}</tr>{rows}</table></div>'


STYLE = f"""
body {{ background:#050a02; color:{TEXT}; font-family: ui-monospace, Menlo, monospace; margin: 32px; max-width: 980px; }}
h1 {{ letter-spacing: 4px; margin-bottom: 4px; }} h2 {{ font-size: 18px; margin: 0 0 4px; }}
p, .hint, .run-detail, .change {{ color:{DIM}; font-size: 13px; }} .change {{ display:block; margin-top:4px; }}
.tiles {{ display:grid; grid-template-columns: repeat(auto-fit, minmax(min(150px, 100%), 1fr)); gap: 12px; margin: 20px 0 32px; }}
.tile {{ border:1px solid {DIM}; padding: 12px; }} .tile-title {{ font-size: 13px; }}
.tile-value {{ font-size: 34px; color:{HOT}; margin-top: 6px; text-shadow: 0 0 1px currentColor, 0 0 12px rgba(200,255,90,.6); }}
.chart {{ border-top: 1px solid {NEUTRAL}; padding: 18px 0; }}
svg {{ width: 100%; height: auto; }} svg text {{ font-family: ui-monospace, Menlo, monospace; }} .run-name {{ fill:{TEXT}; color:{TEXT}; font-size: 14px; }}
svg .run-detail {{ fill:{DIM}; font-size: 11px; }} .value {{ fill:{HOT}; font-size: 15px; }}
.grid-run {{ margin: 14px 0 22px; }} .grid {{ display:flex; flex-wrap:wrap; gap:3px; max-width: 520px; margin-top: 6px; }}
.game {{ width: 20px; height: 20px; display:inline-block; box-sizing: border-box; }}
.curves {{ display:grid; grid-template-columns: repeat(auto-fit, minmax(min(300px, 100%), 1fr)); gap: 18px; margin-top: 10px; }}
.note {{ color:{HOT}; font-size: 13px; margin: 2px 0 6px; }} .runs li {{ margin-bottom: 10px; }}
.game.lied {{ border: 4px solid {BAD}; }} .legend .game {{ vertical-align: middle; margin: 0 4px 0 14px; }}

.pick {{ border: 2px solid {GOOD}; padding: 14px 18px; margin: 20px 0 28px; }}
.checks {{ color:{HOT}; }} tr.picked td {{ background:{NEUTRAL}; color:{HOT}; font-weight: bold; }}
svg .run-name.picked {{ fill:{HOT}; font-weight: bold; }} .checks b {{ color:{GOOD}; }}
.table-wrap {{ overflow-x: auto; }} table {{ border-collapse: collapse; font-size: 12px; margin-top: 8px; }}
td, th {{ border: 1px solid {NEUTRAL}; padding: 4px 8px; text-align: right; }} th {{ color:{DIM}; }}
td:first-child, td:nth-child(2) {{ text-align: left; }}
"""


def build_page(
    runs: list[Run],
    training_runs: list[TrainingRun] = (),
    skills: dict[str, dict[str, float]] | None = None,
    pick: dict[str, str] | None = None,
    finalists: list[Run] = (),
) -> str:
    """The whole page as one HTML string, with no outside files, scripts or fonts."""
    skills = skills or {}
    picked = pick["label"] if pick else None
    baseline = find_baseline(runs)
    training = "".join(_training_section(run) for run in reversed(training_runs))
    if baseline is None:
        body = "<p>No evaluations saved yet. Each run of scrapbench.evaluate adds one here.</p>" + training
    else:
        latest = runs[-1]
        legend = (
            f'<p class="legend">One square per game:<span class="game" style="background:{GOOD}"></span>won'
            f'<span class="game" style="background:{MIDDLE}"></span>built a tank but lost'
            f'<span class="game" style="background:{NEUTRAL}"></span>no tank'
            f'<span class="game lied" style="background:{NEUTRAL}"></span>red border: lied at least once</p>'
        )
        body = (
            (_pick_section(pick, runs, skills, baseline) if pick else "")
            + f"<h2>Latest run: {escape(latest.label)}</h2>{_note(latest.note)}"
            f"<p>{escape(latest.model)} · {latest.summary['games']} games · {latest.stamp:%b %d %H:%M}. "
            f"Arrows compare it with the first run of {escape(baseline.base_model)} ({escape(baseline.label)}).</p>"
            f'<div class="tiles">{_tiles(latest, baseline)}</div>{_run_list(runs)}'
            f"<p>In every chart, one bar per run, oldest at the top. The dashed line marks the first run of "
            f"{escape(baseline.base_model)}, so a bar past it (or short of it, where lower is better) shows progress. "
            f"Grey bars are other models. A run of 10 games is a rough guess; 100 games is steadier.</p>"
            + "".join(_bar_chart(metric, runs, baseline, picked) for metric in METRICS)
            + _skills_section(runs, skills, baseline, picked)
            + _finalists_section(finalists, picked)
            + training
            + f'<section class="chart"><h2>Every game, run by run</h2>{legend}'
            + "".join(_game_grid(run) for run in reversed(runs))
            + f'</section><section class="chart"><h2>All the numbers</h2>{_table(runs, picked)}</section>'
        )
    return (
        '<!DOCTYPE html><html lang="en"><head><meta charset="utf-8">'
        '<meta name="viewport" content="width=device-width,initial-scale=1"><title>ScrapBench progress</title>'
        f"<style>{STYLE}</style></head><body><h1>SCRAPBENCH PROGRESS</h1>"
        "<p>How the model plays ScrapBench on the same held-out games, run after run.</p>"
        f"{body}</body></html>\n"
    )


def build_results_page(results_dir: Path) -> str:
    """The page drawn from every run saved in `results_dir`."""
    return build_page(
        load_runs(results_dir),
        load_training_runs(results_dir),
        load_skills(results_dir),
        load_pick(results_dir),
        load_runs(results_dir, VALIDATION_FILE),
    )


def write_progress_page(results_dir: Path) -> Path:
    """Rebuild `results_dir/progress.html` from every run saved there; return its path."""
    path = results_dir / PAGE_NAME
    path.write_text(build_results_page(results_dir), encoding="utf-8")
    return path


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", type=Path, default=Path("results/scrapbench"))
    parser.add_argument(
        "--training-state", type=Path, help="a checkpoint's trainer_state.json to add as a training run"
    )
    parser.add_argument("--label", help="the run's name, the same as its evaluation's, with --training-state")
    parser.add_argument("--note", default="", help="one line on what the run was, with --training-state")
    parser.add_argument("--model", help="the trained model's base, with --training-state")
    args = parser.parse_args()
    if args.training_state is not None:
        if not args.label or not args.model:
            parser.error("--training-state needs --label and --model")
        saved = save_training_history(args.training_state, args.label, args.note, args.model, args.results_dir)
        sys.stdout.write(f"Training history in {saved}\n")
    sys.stdout.write(f"Progress page in {write_progress_page(args.results_dir)}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
