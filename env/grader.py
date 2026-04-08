# env/grader.py
# Grading logic for all three tasks
# Each grader takes the agent's output and returns a Reward object

from env.models import Reward
from typing import Any, Dict, List
from datetime import datetime


# ─────────────────────────────────────────────────────────
# 🟢 EASY — Grade To-Do Sorting
# ─────────────────────────────────────────────────────────

def grade_todo_sort(agent_output: Any, task_data: Dict) -> Reward:
    """
    Grades the agent's sorted to-do list.
    - 1.0 if order is perfectly correct
    - 0.5 if at least half the items are in the right position
    - 0.0 otherwise (or if output is invalid)
    """
    correct_order = task_data["correct_order"]

    # Validate output type
    if not isinstance(agent_output, list) or len(agent_output) == 0:
        return Reward(
            score=0.0,
            feedback="Invalid output: expected a non-empty list of task titles.",
            is_correct=False,
        )

    # Normalize strings for comparison (strip whitespace, lowercase)
    agent_list = [str(t).strip().lower() for t in agent_output]
    correct_list = [t.strip().lower() for t in correct_order]

    # Perfect match
    if agent_list == correct_list:
        return Reward(score=1.0, feedback="Perfect! All tasks sorted correctly.", is_correct=True)

    # Partial credit: count how many are in the right position
    correct_positions = sum(
        1 for a, c in zip(agent_list, correct_list) if a == c
    )
    ratio = correct_positions / len(correct_list)

    if ratio >= 0.5:
        return Reward(
            score=0.5,
            feedback=f"Partial credit: {correct_positions}/{len(correct_list)} tasks in correct position.",
            is_correct=False,
        )

    return Reward(
        score=0.0,
        feedback=f"Incorrect. Only {correct_positions}/{len(correct_list)} tasks in the right position.",
        is_correct=False,
    )


# ─────────────────────────────────────────────────────────
# 🟡 MEDIUM — Grade Email Classification
# ─────────────────────────────────────────────────────────

VALID_LABELS = {"important", "spam", "normal"}


def grade_email_classify(agent_output: Any, task_data: Dict) -> Reward:
    """
    Grades the agent's email classification.
    - 1.0 for correct label
    - 0.0 for wrong or invalid label
    """
    correct_label = task_data["correct_label"]

    # Validate output
    if not isinstance(agent_output, str) or agent_output.strip() == "":
        return Reward(
            score=0.0,
            feedback="Invalid output: expected a non-empty string ('important', 'spam', or 'normal').",
            is_correct=False,
        )

    predicted = agent_output.strip().lower()

    # Check if label is in the valid set
    if predicted not in VALID_LABELS:
        return Reward(
            score=0.0,
            feedback=f"Invalid label '{predicted}'. Must be one of: {VALID_LABELS}.",
            is_correct=False,
        )

    if predicted == correct_label:
        return Reward(
            score=1.0,
            feedback=f"Correct! Email classified as '{correct_label}'.",
            is_correct=True,
        )

    return Reward(
        score=0.0,
        feedback=f"Wrong. Predicted '{predicted}' but correct label is '{correct_label}'.",
        is_correct=False,
    )


# ─────────────────────────────────────────────────────────
# 🔴 HARD — Grade Schedule Planning
# ─────────────────────────────────────────────────────────

def _parse_time(t: str) -> datetime:
    """Parse HH:MM string into a datetime object for comparison."""
    return datetime.strptime(t.strip(), "%H:%M")


def grade_schedule_plan(agent_output: Any, task_data: Dict) -> Reward:
    """
    Grades the agent's daily schedule.
    Checks for:
    - Valid format (list of dicts with name, start, end)
    - No time conflicts between tasks
    - Correct durations (within ±5 minute tolerance)
    - All tasks from the input are scheduled

    Scoring:
    - 1.0: All tasks scheduled, no conflicts, correct durations
    - 0.5: All tasks present but minor issues (1 conflict or wrong duration)
    - 0.0: Invalid output or severe errors
    """
    required_tasks = {t["name"] for t in task_data["tasks"]}

    # Validate basic structure
    if not isinstance(agent_output, list) or len(agent_output) == 0:
        return Reward(
            score=0.0,
            feedback="Invalid output: expected a non-empty list of scheduled items.",
            is_correct=False,
        )

    issues = []
    scheduled_names = set()

    # Parse schedule items
    parsed_items = []
    for item in agent_output:
        if not isinstance(item, dict):
            issues.append("Each schedule item must be a dict.")
            continue
        name = item.get("name", "")
        start_str = item.get("start", "")
        end_str = item.get("end", "")

        if not name or not start_str or not end_str:
            issues.append(f"Item missing 'name', 'start', or 'end': {item}")
            continue

        try:
            start_dt = _parse_time(start_str)
            end_dt = _parse_time(end_str)
        except ValueError:
            issues.append(f"Cannot parse times for '{name}': start={start_str}, end={end_str}")
            continue

        if end_dt <= start_dt:
            issues.append(f"'{name}' has end time before or equal to start time.")
            continue

        # Check duration matches expected
        expected_task = next((t for t in task_data["tasks"] if t["name"] == name), None)
        if expected_task:
            actual_duration = (end_dt - start_dt).seconds // 60
            expected_duration = expected_task["duration_minutes"]
            if abs(actual_duration - expected_duration) > 5:
                issues.append(
                    f"'{name}' duration mismatch: expected {expected_duration}min, got {actual_duration}min."
                )

        scheduled_names.add(name)
        parsed_items.append((name, start_dt, end_dt))

    # Check all required tasks are scheduled
    missing = required_tasks - scheduled_names
    if missing:
        issues.append(f"Missing tasks: {missing}")

    # Check for time conflicts
    parsed_items.sort(key=lambda x: x[1])  # sort by start time
    for i in range(len(parsed_items) - 1):
        name_a, start_a, end_a = parsed_items[i]
        name_b, start_b, end_b = parsed_items[i + 1]
        if end_a > start_b:
            issues.append(f"Time conflict: '{name_a}' ends at {end_a.strftime('%H:%M')} but '{name_b}' starts at {start_b.strftime('%H:%M')}.")

    # Score based on number of issues
    if len(issues) == 0:
        return Reward(score=1.0, feedback="Perfect schedule! No conflicts, all tasks included.", is_correct=True)
    elif len(issues) <= 1:
        return Reward(
            score=0.5,
            feedback=f"Minor issues found ({len(issues)}): " + " | ".join(issues),
            is_correct=False,
        )
    else:
        return Reward(
            score=0.0,
            feedback=f"Multiple issues found ({len(issues)}): " + " | ".join(issues),
            is_correct=False,
        )
