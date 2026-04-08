# env/models.py
# Pydantic models for TaskMate AI OpenEnv environment
# These define the data structures for observations, actions, and rewards

from pydantic import BaseModel, Field
from typing import Any, Dict, List, Optional


class Observation(BaseModel):
    """
    What the agent sees at each step.
    Contains the current task type and the input data for that task.
    """
    task_type: str = Field(..., description="Type of task: 'todo_sort', 'email_classify', or 'schedule_plan'")
    task_id: int = Field(..., description="Unique identifier for the current task")
    input_data: Dict[str, Any] = Field(..., description="The raw input data the agent must process")
    instructions: str = Field(..., description="Human-readable instructions for the agent")
    step_number: int = Field(default=0, description="Current step number in the episode")


class Action(BaseModel):
    """
    What the agent sends back to the environment.
    The agent fills in its answer inside 'output'.
    """
    task_type: str = Field(..., description="Must match the task_type in the Observation")
    output: Any = Field(..., description="The agent's answer. Format depends on task_type.")


class Reward(BaseModel):
    """
    Feedback given to the agent after each action.
    Score ranges from 0.0 (wrong) to 1.0 (perfect).
    """
    score: float = Field(..., ge=0.0, le=1.0, description="Reward score between 0.0 and 1.0")
    feedback: str = Field(..., description="Human-readable explanation of the score")
    is_correct: bool = Field(..., description="Whether the answer was fully correct")


class StepResult(BaseModel):
    """
    The complete result returned by env.step(action).
    Mirrors the (obs, reward, done, info) tuple standard.
    """
    observation: Optional[Observation] = Field(None, description="Next observation (None if done)")
    reward: Reward = Field(..., description="Reward for the action just taken")
    done: bool = Field(..., description="True when all tasks are completed")
    info: Dict[str, Any] = Field(default_factory=dict, description="Extra debug/metadata info")
