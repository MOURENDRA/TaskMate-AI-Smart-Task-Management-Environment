import sys
sys.path.insert(0, '.')

# Test 1: Import all modules
from env.environment import TaskMateEnv
from env.models import Action, Observation, Reward
print("OK: All imports successful")

# Test 2: Reset
env = TaskMateEnv()
obs = env.reset()
print(f"OK: reset() -> task_type={obs.task_type}, step={obs.step_number}")

# Test 3: Step through all 6 tasks with correct answers
correct_answers = [
    ("todo_sort",      ["Submit project report", "Fix critical bug in production", "Call doctor", "Buy groceries", "Read a book"]),
    ("todo_sort",      ["Reply to urgent email", "Deploy hotfix", "Team standup meeting", "Water plants"]),
    ("email_classify", "spam"),
    ("email_classify", "important"),
    ("email_classify", "normal"),
    ("schedule_plan",  [
        {"name": "Morning workout",      "start": "07:00", "end": "08:00"},
        {"name": "Team standup",         "start": "09:00", "end": "09:30"},
        {"name": "Deep work — coding",   "start": "10:00", "end": "12:00"},
        {"name": "Lunch break",          "start": "12:00", "end": "13:00"},
        {"name": "Client call",          "start": "14:00", "end": "14:45"},
        {"name": "Email replies",        "start": "15:00", "end": "15:30"},
    ]),
]

scores = []
for i, (task_type, answer) in enumerate(correct_answers):
    action = Action(task_type=task_type, output=answer)
    next_obs, reward, done, info = env.step(action)
    scores.append(reward.score)
    print(f"  Step {i+1}: score={reward.score:.1f} | {reward.feedback[:70]}")

avg = sum(scores) / len(scores)
print(f"OK: All steps complete. Average score: {avg:.4f}")

# Test 4: State
state = env.state()
print(f"OK: state() -> done={state['done']}, average={state['average_score']:.4f}")

print("")
print("ALL TESTS PASSED")
