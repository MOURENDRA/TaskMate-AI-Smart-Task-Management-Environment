# scripts/run_inference.py
# Baseline inference script for TaskMate AI
# Uses OpenAI API to run all 3 task types and outputs average score
#
# SETUP:
#   export HF_TOKEN=your_openai_api_key   (Linux/Mac)
#   set HF_TOKEN=your_openai_api_key      (Windows)
#
# RUN:
#   python scripts/run_inference.py

import os
import json
import sys

# ── Add project root to path so we can import env ──
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from openai import OpenAI
from env.environment import TaskMateEnv
from env.models import Action

# ─────────────────────────────────────────────────
# Read API key from environment variable HF_TOKEN
# ─────────────────────────────────────────────────
API_KEY = os.environ.get("HF_TOKEN", "")

if not API_KEY:
    print("❌ ERROR: HF_TOKEN environment variable is not set.")
    print("   Please run: export HF_TOKEN=your_openai_api_key")
    sys.exit(1)

# Initialize the OpenAI client
client = OpenAI(api_key=API_KEY)

# ─────────────────────────────────────────────────
# Prompt builder: turn an Observation into a prompt
# ─────────────────────────────────────────────────

def build_prompt(obs) -> str:
    """
    Converts an Observation into a clear text prompt for the LLM.
    The prompt tells the model exactly what output format to use.
    """
    task_type = obs.task_type

    if task_type == "todo_sort":
        items = obs.input_data["items"]
        items_text = "\n".join(
            f"  - {item['title']} (priority: {item['priority']})"
            for item in items
        )
        return (
            f"You are a task manager AI.\n\n"
            f"Task: Sort the following to-do items by priority: high → medium → low.\n\n"
            f"Items:\n{items_text}\n\n"
            f"Return ONLY a JSON array of task titles in sorted order. Example:\n"
            f'["Task A", "Task B", "Task C"]'
        )

    elif task_type == "email_classify":
        subject = obs.input_data["subject"]
        body = obs.input_data["body"]
        return (
            f"You are an email classifier AI.\n\n"
            f"Classify the following email into exactly one category: important, spam, or normal.\n\n"
            f"Subject: {subject}\n"
            f"Body: {body}\n\n"
            f"Return ONLY one word: important, spam, or normal."
        )

    elif task_type == "schedule_plan":
        tasks = obs.input_data["tasks"]
        tasks_text = "\n".join(
            f"  - {t['name']}: {t['duration_minutes']} minutes, preferred start: {t['preferred_start']}"
            for t in tasks
        )
        return (
            f"You are a scheduling AI.\n\n"
            f"Create a valid daily schedule for the following tasks. "
            f"Each item must have 'name', 'start' (HH:MM), and 'end' (HH:MM). "
            f"Ensure no time conflicts and durations match exactly.\n\n"
            f"Tasks:\n{tasks_text}\n\n"
            f"Return ONLY a JSON array. Example:\n"
            f'[{{"name": "Task", "start": "09:00", "end": "10:00"}}]'
        )

    return obs.instructions


# ─────────────────────────────────────────────────
# Parse LLM response into the right Python type
# ─────────────────────────────────────────────────

def parse_response(task_type: str, raw_text: str):
    """
    Parses the LLM's raw text response into the correct Python type
    for each task.
    """
    raw_text = raw_text.strip()

    if task_type == "todo_sort":
        # Expect a JSON list of strings
        try:
            result = json.loads(raw_text)
            if isinstance(result, list):
                return result
        except json.JSONDecodeError:
            pass
        # Fallback: try to extract lines
        return [line.strip().strip('"').strip("'") for line in raw_text.split("\n") if line.strip()]

    elif task_type == "email_classify":
        # Expect a single word
        word = raw_text.lower().split()[0] if raw_text else ""
        return word

    elif task_type == "schedule_plan":
        # Expect a JSON list of dicts
        try:
            result = json.loads(raw_text)
            if isinstance(result, list):
                return result
        except json.JSONDecodeError:
            pass
        return []

    return raw_text


# ─────────────────────────────────────────────────
# Call the OpenAI API
# ─────────────────────────────────────────────────

def call_llm(prompt: str) -> str:
    """Sends a prompt to OpenAI and returns the raw text response."""
    print(f"\n🤖 Calling LLM...")
    response = client.chat.completions.create(
        model="gpt-4o-mini",   # Use a cheap but capable model
        messages=[
            {"role": "system", "content": "You are a helpful AI assistant. Follow instructions exactly and return only the requested format."},
            {"role": "user",   "content": prompt},
        ],
        temperature=0,          # Deterministic output
        max_tokens=512,
    )
    return response.choices[0].message.content


# ─────────────────────────────────────────────────
# Main inference loop
# ─────────────────────────────────────────────────

def run_inference():
    """
    Runs a full episode through the TaskMate AI environment using an LLM.
    Prints step-by-step results and the final average score.
    """
    print("=" * 60)
    print("🚀 TaskMate AI — OpenEnv Baseline Inference")
    print("=" * 60)

    # Initialize environment
    env = TaskMateEnv()
    obs = env.reset()

    episode_scores = []

    while True:
        print(f"\n{'─' * 50}")
        print(f"📋 Step {obs.step_number + 1} | Task: {obs.task_type.upper()}")
        print(f"📝 Instructions: {obs.instructions}")
        print(f"📥 Input: {json.dumps(obs.input_data, indent=2)}")

        # Build prompt and call LLM
        prompt = build_prompt(obs)
        raw_response = call_llm(prompt)

        print(f"🔁 Raw LLM Response: {raw_response}")

        # Parse response
        parsed_output = parse_response(obs.task_type, raw_response)
        print(f"✅ Parsed Output: {parsed_output}")

        # Create action and step the environment
        action = Action(task_type=obs.task_type, output=parsed_output)
        next_obs, reward, done, info = env.step(action)

        # Print reward
        print(f"🏆 Score: {reward.score:.2f} | Correct: {reward.is_correct}")
        print(f"💬 Feedback: {reward.feedback}")

        episode_scores.append(reward.score)

        if done:
            break

        obs = next_obs

    # Final summary
    avg_score = sum(episode_scores) / len(episode_scores) if episode_scores else 0.0
    print(f"\n{'=' * 60}")
    print(f"🎯 EPISODE COMPLETE")
    print(f"📊 Individual Scores: {[round(s, 2) for s in episode_scores]}")
    print(f"⭐ Average Score: {avg_score:.4f}")
    print(f"{'=' * 60}\n")

    return avg_score


if __name__ == "__main__":
    final_score = run_inference()
    print(f"Final Average Score: {final_score:.4f}")
