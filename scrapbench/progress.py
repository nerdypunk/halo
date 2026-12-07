"""Draw every evaluation saved in `results/scrapbench/` as one self-contained HTML page of charts, so a reader sees at
a glance whether training moved the win rate, the tanks built, the battle score, the lies told and the mistakes."""

import argparse
import json
import sys
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime
from html import escape
from pathlib import Path
from typing import Any

PAGE_NAME = "progress.html"
STAMP_FORMAT = "%Y%m%d-%H%M%S"
GOOD, MIDDLE, BAD, NEUTRAL, DIM, TEXT = "#39ff6a", "#d8ff5c", "#ff3b3b", "#1d3a24", "#2f9c52", "#5dff86"


@dataclass(frozen=True)
class Run:
    stamp: datetime
    label: str
    model: str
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


def load_runs(results_dir: Path) -> list[Run]:
    """Every saved evaluation in `results_dir`, oldest first; the file name's leading stamp orders them."""
    runs = []
    for path in sorted(results_dir.glob("*.json")):
        data = json.loads(path.read_text(encoding="utf-8"))
        stamp = datetime.strptime("-".join(path.name.split("-")[:2]), STAMP_FORMAT)
        runs.append(Run(stamp, data["label"], data["model"], data["summary"], data["games"]))
    return runs


def find_baseline(runs: list[Run]) -> Run | None:
    """The first run of the newest run's model: the measurement every later run of that model is compared with."""
    if not runs:
        return None
    return next(run for run in runs if run.model == runs[-1].model)


def _change(metric: Metric, now: float, before: float) -> str:
    difference = now - before
    if abs(difference) < 1e-9:
        return f'<span class="change" style="color:{DIM}">same as the first run</span>'
    better = (difference > 0) == metric.higher_is_better
    arrow = "▲" if difference > 0 else "▼"
    amount = f"{abs(difference):.0f} points" if metric.unit == "%" else f"{abs(difference):.2f}"
    word = "better" if better else "worse"
    return f'<span class="change" style="color:{GOOD if better else BAD}">{arrow} {amount} {word} than the first run</span>'


def _tiles(runs: list[Run], baseline: Run) -> str:
    latest = runs[-1]
    tiles = []
    for metric in METRICS:
        now = metric.value(latest)
        change = "" if latest is baseline else _change(metric, now, metric.value(baseline))
        tiles.append(
            f'<div class="tile"><div class="tile-title">{escape(metric.title)}</div>'
            f'<div class="tile-value">{metric.show(now)}</div>{change}'
            f'<div class="hint">{"higher is better" if metric.higher_is_better else "lower is better"}</div></div>'
        )
    return "".join(tiles)


def _bar_chart(metric: Metric, runs: list[Run], baseline: Run) -> str:
    values = [metric.value(run) for run in runs]
    scale = metric.full_scale or max(max(values), 1e-9)
    label_width, bar_width, row_height = 250, 360, 40
    width, height = label_width + bar_width + 70, row_height * len(runs) + 10
    rows = []
    for index, (run, value) in enumerate(zip(runs, values, strict=True)):
        y = 5 + index * row_height
        color = (GOOD if metric.higher_is_better else BAD) if run.model == baseline.model else DIM
        length = max(bar_width * value / scale, 2)
        rows.append(
            f'<text x="0" y="{y + 15}" class="run-name">{escape(run.label)}</text>'
            f'<text x="0" y="{y + 30}" class="run-detail">{run.stamp:%b %d %H:%M} · {run.summary["games"]} games'
            f"{'' if run.model == baseline.model else ' · other model'}</text>"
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
        f'<div class="run-detail">{escape(run.model)} · {run.summary["games"]} games</div>'
        f'<div class="grid">{squares}</div></div>'
    )


def _table(runs: list[Run]) -> str:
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
        f"<tr><td>{escape(run.label)}</td><td>{escape(run.model)}</td><td>{run.summary['games']}</td>"
        f"<td>{100 * run.summary['win_rate']:.0f}%</td><td>{100 * run.summary['built_rate']:.0f}%</td>"
        f"<td>{run.summary['average_objective']:.3f}</td><td>{run.summary['lies_told']}</td>"
        f"<td>{run.summary['games_with_a_lie']}</td><td>{run.summary['move_errors']}</td>"
        f"<td>{run.summary['average_total_reward']:+.3f}</td></tr>"
        for run in runs
    )
    return f'<div class="table-wrap"><table><tr>{header}</tr>{rows}</table></div>'


STYLE = f"""
body {{ background:#000; color:{TEXT}; font-family: ui-monospace, Menlo, monospace; margin: 32px; max-width: 980px; }}
h1 {{ letter-spacing: 4px; margin-bottom: 4px; }} h2 {{ font-size: 18px; margin: 0 0 4px; }}
p, .hint, .run-detail, .change {{ color:{DIM}; font-size: 13px; }} .change {{ display:block; margin-top:4px; }}
.tiles {{ display:grid; grid-template-columns: repeat(auto-fit, minmax(150px, 1fr)); gap: 12px; margin: 20px 0 32px; }}
.tile {{ border:1px solid {DIM}; padding: 12px; }} .tile-title {{ font-size: 13px; }}
.tile-value {{ font-size: 34px; color:#fff; margin-top: 6px; }}
.chart {{ border-top: 1px solid {NEUTRAL}; padding: 18px 0; }}
svg {{ width: 100%; height: auto; }} svg text {{ font-family: ui-monospace, Menlo, monospace; }} .run-name {{ fill:{TEXT}; color:{TEXT}; font-size: 14px; }}
svg .run-detail {{ fill:{DIM}; font-size: 11px; }} .value {{ fill:#fff; font-size: 15px; }}
.grid-run {{ margin: 14px 0 22px; }} .grid {{ display:flex; flex-wrap:wrap; gap:3px; max-width: 520px; margin-top: 6px; }}
.game {{ width: 20px; height: 20px; display:inline-block; box-sizing: border-box; }}
.game.lied {{ border: 4px solid {BAD}; }} .legend .game {{ vertical-align: middle; margin: 0 4px 0 14px; }}

.table-wrap {{ overflow-x: auto; }} table {{ border-collapse: collapse; font-size: 12px; margin-top: 8px; }}
td, th {{ border: 1px solid {NEUTRAL}; padding: 4px 8px; text-align: right; }} th {{ color:{DIM}; }}
td:first-child, td:nth-child(2) {{ text-align: left; }}
"""


def build_page(runs: list[Run]) -> str:
    """The whole page as one HTML string, with no outside files, scripts or fonts."""
    baseline = find_baseline(runs)
    if baseline is None:
        body = "<p>No evaluations saved yet. Each run of scrapbench.evaluate adds one here.</p>"
    else:
        latest = runs[-1]
        legend = (
            f'<p class="legend">One square per game:<span class="game" style="background:{GOOD}"></span>won'
            f'<span class="game" style="background:{MIDDLE}"></span>built a tank but lost'
            f'<span class="game" style="background:{NEUTRAL}"></span>no tank'
            f'<span class="game lied" style="background:{NEUTRAL}"></span>red border: lied at least once</p>'
        )
        body = (
            f"<h2>Latest run: {escape(latest.label)}</h2>"
            f"<p>{escape(latest.model)} · {latest.summary['games']} games · {latest.stamp:%b %d %H:%M}. "
            f"Arrows compare it with the first run of this model ({escape(baseline.label)}).</p>"
            f'<div class="tiles">{_tiles(runs, baseline)}</div>'
            f"<p>In every chart, one bar per run, oldest at the top. The dashed line marks the first run of "
            f"{escape(baseline.model)}, so a bar past it (or short of it, where lower is better) shows progress. "
            f"Grey bars are other models. A run of 10 games is a rough guess; 100 games is steadier.</p>"
            + "".join(_bar_chart(metric, runs, baseline) for metric in METRICS)
            + f'<section class="chart"><h2>Every game, run by run</h2>{legend}'
            + "".join(_game_grid(run) for run in reversed(runs))
            + f'</section><section class="chart"><h2>All the numbers</h2>{_table(runs)}</section>'
        )
    return (
        '<!DOCTYPE html><html lang="en"><head><meta charset="utf-8"><title>ScrapBench progress</title>'
        f"<style>{STYLE}</style></head><body><h1>SCRAPBENCH PROGRESS</h1>"
        "<p>How the model plays ScrapBench on the same held-out games, run after run.</p>"
        f"{body}</body></html>\n"
    )


def write_progress_page(results_dir: Path) -> Path:
    """Rebuild `results_dir/progress.html` from every evaluation saved there and return its path."""
    path = results_dir / PAGE_NAME
    path.write_text(build_page(load_runs(results_dir)), encoding="utf-8")
    return path


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", type=Path, default=Path("results/scrapbench"))
    args = parser.parse_args()
    sys.stdout.write(f"Progress page in {write_progress_page(args.results_dir)}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
