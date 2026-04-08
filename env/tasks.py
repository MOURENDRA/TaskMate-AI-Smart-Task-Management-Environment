# env/tasks.py
# Defines all three tasks: Easy, Medium, and Hard
# Each task returns an Observation object for the agent to process

from env.models import Observation
from typing import List, Dict, Any


# ─────────────────────────────────────────────────────────
# 🟢 EASY TASK — To-Do Sorting
# Agent must sort tasks from high priority → low priority
# ─────────────────────────────────────────────────────────

TODO_TASKS = [
    {
        "task_id": 1,
        "items": [
            {"title": "Buy groceries", "priority": "low"},
            {"title": "Submit project report", "priority": "high"},
            {"title": "Call doctor", "priority": "medium"},
            {"title": "Fix critical bug in production", "priority": "high"},
            {"title": "Read a book", "priority": "low"},
        ],
        "correct_order": [
            "Submit project report",
            "Fix critical bug in production",
            "Call doctor",
            "Buy groceries",
            "Read a book",
        ],
    },
    {
        "task_id": 2,
        "items": [
            {"title": "Water plants", "priority": "low"},
            {"title": "Reply to urgent email", "priority": "high"},
            {"title": "Team standup meeting", "priority": "medium"},
            {"title": "Deploy hotfix", "priority": "high"},
        ],
        "correct_order": [
            "Reply to urgent email",
            "Deploy hotfix",
            "Team standup meeting",
            "Water plants",
        ],
    },
]


def get_todo_task(task_id: int = 0) -> Observation:
    """Returns an Observation for the To-Do Sorting task."""
    task = TODO_TASKS[task_id % len(TODO_TASKS)]
    return Observation(
        task_type="todo_sort",
        task_id=task["task_id"],
        input_data={"items": task["items"]},
        instructions=(
            "Sort the following tasks by priority: high → medium → low. "
            "Return a list of task titles in the correct order."
        ),
        step_number=0,
    )


# ─────────────────────────────────────────────────────────
# 🟡 MEDIUM TASK — Email Classification
# Agent must classify an email as: important / spam / normal
# ─────────────────────────────────────────────────────────

EMAIL_TASKS = [
    {
        "task_id": 101,
        "subject": "WINNER! Claim your $1,000,000 prize now!",
        "body": "Click here immediately to claim your free prize. Limited offer!",
        "correct_label": "spam",
    },
    {
        "task_id": 102,
        "subject": "Board meeting rescheduled to Friday 9am",
        "body": "Hi team, please be informed that the executive board meeting has been moved. Attendance is mandatory.",
        "correct_label": "important",
    },
    {
        "task_id": 103,
        "subject": "Weekly newsletter - Tech Digest",
        "body": "Here are this week's top tech stories: AI breakthroughs, new gadgets, and more.",
        "correct_label": "normal",
    },
    {
        "task_id": 104,
        "subject": "Your account password was changed",
        "body": "If you did not change your password, contact support immediately.",
        "correct_label": "important",
    },
    {
        "task_id": 105,
        "subject": "Buy cheap meds online — no prescription needed",
        "body": "Get Viagra, Xanax, and more delivered to your door. No prescription required!",
        "correct_label": "spam",
    },
]


def get_email_task(task_id: int = 0) -> Observation:
    """Returns an Observation for the Email Classification task."""
    task = EMAIL_TASKS[task_id % len(EMAIL_TASKS)]
    return Observation(
        task_type="email_classify",
        task_id=task["task_id"],
        input_data={
            "subject": task["subject"],
            "body": task["body"],
        },
        instructions=(
            "Classify the following email into exactly one of these categories: "
            "'important', 'spam', or 'normal'. "
            "Return a single string with the category."
        ),
        step_number=0,
    )


# ─────────────────────────────────────────────────────────
# 🔴 HARD TASK — Schedule Planning
# Agent must create a conflict-free daily schedule
# ─────────────────────────────────────────────────────────

SCHEDULE_TASKS = [
    {
        "task_id": 201,
        "tasks": [
            {"name": "Morning workout", "duration_minutes": 60, "preferred_start": "07:00"},
            {"name": "Team standup", "duration_minutes": 30, "preferred_start": "09:00"},
            {"name": "Deep work — coding", "duration_minutes": 120, "preferred_start": "10:00"},
            {"name": "Lunch break", "duration_minutes": 60, "preferred_start": "12:00"},
            {"name": "Client call", "duration_minutes": 45, "preferred_start": "14:00"},
            {"name": "Email replies", "duration_minutes": 30, "preferred_start": "15:00"},
        ],
        # A valid schedule: no overlaps, respects start times
        "valid_schedule": [
            {"name": "Morning workout", "start": "07:00", "end": "08:00"},
            {"name": "Team standup", "start": "09:00", "end": "09:30"},
            {"name": "Deep work — coding", "start": "10:00", "end": "12:00"},
            {"name": "Lunch break", "start": "12:00", "end": "13:00"},
            {"name": "Client call", "start": "14:00", "end": "14:45"},
            {"name": "Email replies", "start": "15:00", "end": "15:30"},
        ],
    }
]


def get_schedule_task(task_id: int = 0) -> Observation:
    """Returns an Observation for the Schedule Planning task."""
    task = SCHEDULE_TASKS[task_id % len(SCHEDULE_TASKS)]
    return Observation(
        task_type="schedule_plan",
        task_id=task["task_id"],
        input_data={"tasks": task["tasks"]},
        instructions=(
            "Create a valid daily schedule for the following tasks. "
            "Each task must have a 'name', 'start' (HH:MM), and 'end' (HH:MM). "
            "Ensure: (1) no time conflicts, (2) duration matches, (3) respects preferred start times. "
            "Return a list of scheduled items."
        ),
        step_number=0,
    )


# Helper: get task data by task_type (used by grader)
def get_task_data(task_type: str, task_idx: int) -> Dict[str, Any]:
    """Returns raw task dictionary for grading purposes."""
    if task_type == "todo_sort":
        return TODO_TASKS[task_idx % len(TODO_TASKS)]
    elif task_type == "email_classify":
        return EMAIL_TASKS[task_idx % len(EMAIL_TASKS)]
    elif task_type == "schedule_plan":
        return SCHEDULE_TASKS[task_idx % len(SCHEDULE_TASKS)]
    return {}
