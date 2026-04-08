# env/environment.py
# Core OpenEnv interface for TaskMate AI
# Implements: step(), reset(), state()

from env.models import Action, Observation, Reward, StepResult
from env.tasks import get_todo_task, get_email_task, get_schedule_task, get_task_data
from env.grader import grade_todo_sort, grade_email_classify, grade_schedule_plan
from typing import Any, Dict, List, Optional, Tuple


# The ordered list of tasks the agent will complete in one episode
TASK_SEQUENCE = [
    {"type": "todo_sort",      "idx": 0},  # 🟢 Easy
    {"type": "todo_sort",      "idx": 1},  # 🟢 Easy (second variant)
    {"type": "email_classify", "idx": 0},  # 🟡 Medium
    {"type": "email_classify", "idx": 1},  # 🟡 Medium (second variant)
    {"type": "email_classify", "idx": 2},  # 🟡 Medium (third variant)
    {"type": "schedule_plan",  "idx": 0},  # 🔴 Hard
]


class TaskMateEnv:
    """
    TaskMate AI — OpenEnv Smart Task Manager Environment

    Follows the OpenEnv interface:
      - reset()  → returns the first Observation
      - step(action) → returns (Observation, Reward, done, info)
      - state()  → returns full internal state as a dict

    The agent progresses through 6 tasks total: 2 easy, 3 medium, 1 hard.
    """

    def __init__(self):
        # Internal state variables
        self._current_step: int = 0          # Which task we're on
        self._total_steps: int = len(TASK_SEQUENCE)
        self._scores: List[float] = []       # History of all rewards
        self._done: bool = False
        self._current_obs: Optional[Observation] = None

    # ──────────────────────────────────────────────
    # reset(): Start a fresh episode
    # ──────────────────────────────────────────────
    def reset(self) -> Observation:
        """
        Resets the environment to its initial state.
        Returns the first Observation the agent should act on.
        """
        self._current_step = 0
        self._scores = []
        self._done = False
        self._current_obs = self._get_observation(self._current_step)
        return self._current_obs

    # ──────────────────────────────────────────────
    # step(action): Process agent's action
    # ──────────────────────────────────────────────
    def step(self, action: Action) -> Tuple[Optional[Observation], Reward, bool, Dict[str, Any]]:
        """
        Executes one step in the environment.

        Args:
            action: An Action object with the agent's output.

        Returns:
            (next_observation, reward, done, info)
        """
        # Guard: don't step past the end
        if self._done:
            penalty = Reward(
                score=0.0,
                feedback="Episode is already done. Call reset() to start a new episode.",
                is_correct=False,
            )
            return None, penalty, True, {"warning": "stepped after done"}

        # Guard: validate action matches current task
        task_meta = TASK_SEQUENCE[self._current_step]
        if action.task_type != task_meta["type"]:
            penalty = Reward(
                score=0.0,
                feedback=(
                    f"Action task_type '{action.task_type}' does not match "
                    f"expected '{task_meta['type']}'."
                ),
                is_correct=False,
            )
            return self._current_obs, penalty, False, {"error": "task_type_mismatch"}

        # Grade the action
        task_data = get_task_data(task_meta["type"], task_meta["idx"])
        reward = self._grade(task_meta["type"], action.output, task_data)

        # Record score
        self._scores.append(reward.score)

        # Advance to next task
        self._current_step += 1

        # Check if episode is done
        if self._current_step >= self._total_steps:
            self._done = True
            next_obs = None
        else:
            next_obs = self._get_observation(self._current_step)
            next_obs.step_number = self._current_step

        self._current_obs = next_obs

        # Build info dict
        info = {
            "step": self._current_step,
            "total_steps": self._total_steps,
            "scores_so_far": self._scores,
            "average_score": sum(self._scores) / len(self._scores) if self._scores else 0.0,
        }

        return next_obs, reward, self._done, info

    # ──────────────────────────────────────────────
    # state(): Return full internal state
    # ──────────────────────────────────────────────
    def state(self) -> Dict[str, Any]:
        """
        Returns the current state of the environment.
        Useful for debugging and logging.
        """
        return {
            "current_step": self._current_step,
            "total_steps": self._total_steps,
            "done": self._done,
            "scores": self._scores,
            "average_score": sum(self._scores) / len(self._scores) if self._scores else 0.0,
            "current_observation": self._current_obs.model_dump() if self._current_obs else None,
            "task_sequence": TASK_SEQUENCE,
        }

    # ──────────────────────────────────────────────
    # Private helpers
    # ──────────────────────────────────────────────
    def _get_observation(self, step_idx: int) -> Observation:
        """Creates the Observation for the given step index."""
        task_meta = TASK_SEQUENCE[step_idx]
        task_type = task_meta["type"]
        task_idx = task_meta["idx"]

        if task_type == "todo_sort":
            obs = get_todo_task(task_idx)
        elif task_type == "email_classify":
            obs = get_email_task(task_idx)
        elif task_type == "schedule_plan":
            obs = get_schedule_task(task_idx)
        else:
            raise ValueError(f"Unknown task type: {task_type}")

        obs.step_number = step_idx
        return obs

    def _grade(self, task_type: str, output: Any, task_data: Dict) -> Reward:
        """Routes grading to the correct grader function."""
        if task_type == "todo_sort":
            return grade_todo_sort(output, task_data)
        elif task_type == "email_classify":
            return grade_email_classify(output, task_data)
        elif task_type == "schedule_plan":
            return grade_schedule_plan(output, task_data)
        else:
            return Reward(
                score=0.0,
                feedback=f"Unknown task type: {task_type}",
                is_correct=False,
            )
