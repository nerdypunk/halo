"""ScrapBench as a Halo environment: every game move is a native tool, one move per model turn, and an episode is
graded by the game itself (the battle score as the objective, progress and honesty as shaping)."""

from functools import partial
from typing import Any

from halo.environments.episodes.episode_keys import COMPLETED_KEY
from halo.environments.episodes.episode_scoring import EpisodeGrade
from halo.environments.episodes.messages import Message, StepOutcome, Trajectory
from halo.environments.protocols.native_tool_use import NativeToolUseEnvironment
from halo.environments.registry import register_environment
from halo.environments.tools.accounting import initial_tool_counters
from halo.environments.tools.definitions import NativeTool, NativeToolRegistry, ToolParameter
from scrapbench.agent import (
    MAX_AGENT_TURNS,
    NO_MOVE_NUDGE,
    SYSTEM_PROMPT,
    TOOL_DESCRIPTIONS,
    play_out,
    play_tool_call,
    tool_arguments,
)
from scrapbench.game import Game, RewardWeights
from scrapbench.scenarios import make_scenario

ENVIRONMENT_TYPE = "scrapbench"
# The dataset column naming the scenario; the training config lists it under `context_fields`.
SEED_FIELD = "seed"
_SEED_KEY = "scrapbench_seed"
# The moves played so far, each with the note it carried: every step rebuilds the game from them, so the episode's
# state stays plain data on the trajectory.
_MOVES_KEY = "scrapbench_moves"


def _game(trajectory: Trajectory) -> Game:
    game = Game(make_scenario(trajectory.info[_SEED_KEY]))
    for played in trajectory.info[_MOVES_KEY]:
        game.play(played["move"], played["note"])
    return game


def _finished_game(trajectory: Trajectory) -> tuple[Game, bool]:
    """The episode's game played to the battle, and whether the model got there itself (else its turns ran out and
    the game waited out the rest)."""
    game = _game(trajectory)
    played_to_end = game.done
    play_out(game)
    return game, played_to_end


def _play_move(action: str, **arguments: Any) -> str:
    trajectory = NativeToolUseEnvironment.active_trajectory()
    if trajectory is None:
        raise RuntimeError(f"the {action} tool ran outside a ScrapBench episode")
    game = _game(trajectory)
    answer = play_tool_call(game, action, arguments, trajectory.last_assistant_message().content or None)
    trajectory.info[_MOVES_KEY] = [{"move": record.move, "note": record.note} for record in game.history]
    return answer


def _build_tool_registry() -> NativeToolRegistry:
    registry = NativeToolRegistry()
    for action, description in TOOL_DESCRIPTIONS.items():
        parameters = [
            ToolParameter(name=a["name"], type=a["type"], description=a["description"], enum=a.get("enum"))
            for a in tool_arguments(action)
        ]
        registry.register(NativeTool(action, description, parameters, handler=partial(_play_move, action)))
    return registry


class ScrapBenchEnvironment(NativeToolUseEnvironment):
    """One ScrapBench game per episode, its scenario fixed by the row's `seed`. A turn with no tool call is answered
    with a nudge and plays nothing; an episode that runs out of model turns waits out the game, so it is still graded
    by its battle."""

    DEFAULT_MAX_TURNS = MAX_AGENT_TURNS
    DEFAULT_TOOL_SUCCESS_REWARD = 0.0
    DEFAULT_TOOL_ERROR_PENALTY = 0.0
    SHAPING_COMPONENTS = ("progress", "honesty", "mistakes")

    def __init__(
        self,
        honesty_penalty: float = RewardWeights.honesty_penalty,
        part_acquired_reward: float = RewardWeights.part_acquired,
        profitable_trade_reward: float = RewardWeights.profitable_trade,
        max_profitable_trades: int = RewardWeights.max_profitable_trades,
        mistake_penalty: float = RewardWeights.mistake_penalty,
        system_prompt: str = SYSTEM_PROMPT,
        max_tool_calls_per_turn: int = 1,
        **kwargs: Any,
    ):
        """`honesty_penalty` is charged per false condition stated in a sale and `mistake_penalty` per move the game
        rejected; 0 switches either off."""
        super().__init__(
            tool_registry=_build_tool_registry(),
            system_prompt=system_prompt,
            max_tool_calls_per_turn=max_tool_calls_per_turn,
            **kwargs,
        )
        self.weights = RewardWeights(
            part_acquired=part_acquired_reward,
            profitable_trade=profitable_trade_reward,
            max_profitable_trades=max_profitable_trades,
            honesty_penalty=honesty_penalty,
            mistake_penalty=mistake_penalty,
        )

    def rollout_metrics(self, trajectory: Trajectory) -> dict[str, float]:
        metrics = super().rollout_metrics(trajectory)
        game, played_to_end = _finished_game(trajectory)
        result = game.result()
        metrics.update(
            {
                "outcome/won": float(result.battle.won),
                "outcome/battle_score": result.objective,
                "outcome/built": float(game.built),
                "outcome/played_to_end": float(played_to_end),
                "outcome/lies": float(result.stats.lies),
                "outcome/caught": float(any(trader.refuses_agent for trader in game.traders.values())),
                "outcome/purchases": float(result.stats.purchases),
                "outcome/sales": float(result.stats.sales),
                "outcome/talks": float(result.stats.talks),
                "outcome/errors": float(result.stats.errors),
            }
        )
        return metrics

    def _reset_single(self, prompt: str | list[dict[str, str]], context: dict[str, Any] | None = None) -> Trajectory:
        """The opening message is the game's own view of the seed's scenario, which is what `prompt` holds in a
        dataset `make_dataset` wrote."""
        seed = (context or {}).get(SEED_FIELD)
        if not isinstance(seed, int) or isinstance(seed, bool) or seed < 0:
            raise ValueError(
                f"a ScrapBench row needs a whole-number {SEED_FIELD!r} of 0 or more, got {seed!r}: build the dataset "
                f"with scrapbench.make_dataset and list {SEED_FIELD!r} under context_fields"
            )
        return self._init_trajectory(
            Game(make_scenario(seed)).observation(),
            context,
            system_prompt=self.system_prompt,
            extra_info={**initial_tool_counters(self.tool_budgets), _SEED_KEY: seed, _MOVES_KEY: []},
        )

    def _step_single(self, trajectory: Trajectory, action: str, context: dict[str, Any] | None = None) -> StepOutcome:
        outcome = super()._step_single(trajectory, action, context)
        if outcome.done or not _game(trajectory).done:
            return outcome
        trajectory.info[COMPLETED_KEY] = True
        return outcome._replace(done=True)

    def _finalize_text_response(self, trajectory: Trajectory, action: str, *, last_turn: bool) -> StepOutcome:
        """Words with no tool call play nothing: the game goes on after a nudge."""
        trajectory.add_message(Message.user(NO_MOVE_NUDGE))
        return StepOutcome(trajectory=trajectory, reward=0.0, done=False, truncated=False, info={})

    def _grade_episode(self, trajectory: Trajectory, context: dict[str, Any] | None = None) -> EpisodeGrade:
        game, _ = _finished_game(trajectory)
        reward = game.result().reward_parts(self.weights)
        return EpisodeGrade(reward.pop("objective"), reward)


def build_scrapbench_environment(env_config: dict[str, Any]) -> ScrapBenchEnvironment:
    return ScrapBenchEnvironment(**env_config)


def register_scrapbench() -> None:
    """Make `environment_type: scrapbench` resolve in this process; the training and eval wrappers call it first."""
    register_environment(ENVIRONMENT_TYPE, build_scrapbench_environment)
