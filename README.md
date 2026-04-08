# 🧠 TaskMate AI — OpenEnv Smart Task Manager Environment

[![OpenEnv](https://img.shields.io/badge/OpenEnv-Compliant-blue?style=flat-square)](https://openenv.ai)
[![Python](https://img.shields.io/badge/Python-3.11+-green?style=flat-square)](https://python.org)
[![License](https://img.shields.io/badge/License-MIT-yellow?style=flat-square)](LICENSE)
[![Hackathon](https://img.shields.io/badge/Meta-OpenEnv%20Hackathon-orange?style=flat-square)](#)

> A real-world AI training environment simulating smart task management activities — built for the **Meta OpenEnv Hackathon**.

---

## 📌 Overview

**TaskMate AI** is a fully compliant [OpenEnv](https://openenv.ai) environment where an AI agent learns to handle everyday productivity tasks:

| # | Task | Difficulty | Goal |
|---|------|------------|------|
| 🟢 | **To-Do Prioritization** | Easy | Sort tasks by priority (high → low) |
| 🟡 | **Email Classification** | Medium | Label emails: `important` / `spam` / `normal` |
| 🔴 | **Schedule Planning** | Hard | Build a conflict-free daily calendar |

Each task exposes a standardized `Observation → Action → Reward` loop, making it easy to plug in any AI agent or LLM.

---

## 📁 Project Structure

```
taskmate-ai/
│
├── env/
│   ├── __init__.py        # Package exports
│   ├── environment.py     # Core OpenEnv class (step, reset, state)
│   ├── models.py          # Pydantic models: Observation, Action, Reward
│   ├── tasks.py           # Task definitions and sample data
│   └── grader.py          # Reward/ scoring logic per task
│
├── scripts/
│   └── run_inference.py   # Baseline inference script (uses OpenAI API)
│
├── app.py                 # Optional FastAPI server (REST API)
├── openenv.yaml           # OpenEnv specification file
├── requirements.txt       # Python dependencies
├── Dockerfile             # Container definition
└── README.md              # This file
```

---

## 🔌 OpenEnv Interface

The environment strictly follows the OpenEnv standard:

```python
from env.environment import TaskMateEnv
from env.models import Action

env = TaskMateEnv()

# 1. Reset — get first observation
obs = env.reset()

# 2. Step — take an action
action = Action(task_type=obs.task_type, output=your_answer)
next_obs, reward, done, info = env.step(action)

# 3. State — inspect environment internals
state = env.state()
```

### Observation Format

```json
{
  "task_type": "todo_sort",
  "task_id": 1,
  "input_data": {
    "items": [
      {"title": "Submit project report", "priority": "high"},
      {"title": "Buy groceries", "priority": "low"}
    ]
  },
  "instructions": "Sort the following tasks by priority: high → medium → low.",
  "step_number": 0
}
```

### Action Format

```json
{
  "task_type": "todo_sort",
  "output": ["Submit project report", "Buy groceries"]
}
```

### Reward Format

```json
{
  "score": 1.0,
  "feedback": "Perfect! All tasks sorted correctly.",
  "is_correct": true
}
```

---

## 🎯 Task Details

### 🟢 Task 1 — To-Do Prioritization (Easy)

**Goal**: Given a list of tasks with priorities (`high`, `medium`, `low`), sort them from highest to lowest priority.

**Input Example**:
```json
{
  "items": [
    {"title": "Buy groceries", "priority": "low"},
    {"title": "Fix critical bug", "priority": "high"},
    {"title": "Call doctor", "priority": "medium"}
  ]
}
```

**Expected Output**:
```json
["Fix critical bug", "Call doctor", "Buy groceries"]
```

**Reward**:
- `1.0` — All items in correct order
- `0.5` — At least 50% of items in correct position
- `0.0` — Less than 50% correct or invalid output

---

### 🟡 Task 2 — Email Classification (Medium)

**Goal**: Classify an email into `important`, `spam`, or `normal`.

**Input Example**:
```json
{
  "subject": "WINNER! Claim your $1,000,000 prize now!",
  "body": "Click here immediately to claim your free prize."
}
```

**Expected Output**:
```
"spam"
```

**Reward**:
- `1.0` — Correct label
- `0.0` — Wrong or invalid label

---

### 🔴 Task 3 — Schedule Planning (Hard)

**Goal**: Build a valid daily schedule with no time conflicts, correct durations, and all tasks included.

**Input Example**:
```json
{
  "tasks": [
    {"name": "Team standup", "duration_minutes": 30, "preferred_start": "09:00"},
    {"name": "Deep work", "duration_minutes": 120, "preferred_start": "10:00"}
  ]
}
```

**Expected Output**:
```json
[
  {"name": "Team standup", "start": "09:00", "end": "09:30"},
  {"name": "Deep work", "start": "10:00", "end": "12:00"}
]
```

**Reward**:
- `1.0` — No conflicts, all tasks present, correct durations
- `0.5` — 1 minor issue (conflict or duration mismatch)
- `0.0` — Multiple issues or invalid format

---

## 🚀 Setup & Running

### Prerequisites
- Python 3.11+
- An OpenAI API key (set as `HF_TOKEN`)

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

### 2. Set your API key

```bash
# Linux / Mac
export HF_TOKEN=your_openai_api_key

# Windows
set HF_TOKEN=your_openai_api_key
```

### 3. Run baseline inference

```bash
python scripts/run_inference.py
```

### 4. (Optional) Start the FastAPI server

```bash
uvicorn app:app --reload --port 7860
```

Then visit `http://localhost:7860/docs` for interactive API docs.

---

## 🐳 Docker

### Build the image

```bash
docker build -t taskmate-ai .
```

### Run inference

```bash
docker run -e HF_TOKEN=your_openai_api_key taskmate-ai
```

### Run as FastAPI server

```bash
docker run -p 7860:7860 -e HF_TOKEN=your_openai_api_key \
  taskmate-ai uvicorn app:app --host 0.0.0.0 --port 7860
```

---

## 📊 Baseline Scores

Tested with `gpt-4o-mini` (temperature=0):

| Task | Score |
|------|-------|
| To-Do Sorting (easy #1) | 1.0 |
| To-Do Sorting (easy #2) | 1.0 |
| Email Classification #1 | 1.0 |
| Email Classification #2 | 1.0 |
| Email Classification #3 | 1.0 |
| Schedule Planning (hard) | 0.5 |
| **Average** | **~0.92** |

---

## 🔧 Quick Usage Example

```python
from env.environment import TaskMateEnv
from env.models import Action

env = TaskMateEnv()
obs = env.reset()

# Episode loop
while True:
    print(f"Task: {obs.task_type}")
    print(f"Input: {obs.input_data}")

    # Your agent logic here
    if obs.task_type == "email_classify":
        output = "spam"  # Simple rule
    elif obs.task_type == "todo_sort":
        items = obs.input_data["items"]
        priority_map = {"high": 0, "medium": 1, "low": 2}
        sorted_items = sorted(items, key=lambda x: priority_map[x["priority"]])
        output = [item["title"] for item in sorted_items]
    else:
        output = []

    action = Action(task_type=obs.task_type, output=output)
    obs, reward, done, info = env.step(action)

    print(f"Score: {reward.score} | {reward.feedback}\n")

    if done:
        print(f"Final average score: {info['average_score']:.2f}")
        break
```

---

## 🏷️ Tags

`openenv` · `task-management` · `nlp` · `classification` · `planning` · `productivity` · `ai-agent`

---

## 📄 License

MIT License — feel free to use, modify, and distribute.
