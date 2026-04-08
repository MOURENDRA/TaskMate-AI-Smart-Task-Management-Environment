# app.py
# Optional FastAPI server — exposes TaskMate AI as an HTTP endpoint
# This makes the environment accessible as a REST API.
#
# Run locally:  uvicorn app:app --reload --port 7860
# Docker:       docker run -p 7860:7860 taskmate-ai uvicorn app:app --host 0.0.0.0 --port 7860

from fastapi import FastAPI, HTTPException
from fastapi.responses import JSONResponse
from env.environment import TaskMateEnv
from env.models import Action, Observation
from typing import Any, Dict

# Create FastAPI app
app = FastAPI(
    title="TaskMate AI — OpenEnv API",
    description="Smart Task Manager Environment following the OpenEnv standard",
    version="1.0.0",
)

# Global environment instance (one per server instance)
env = TaskMateEnv()


@app.get("/", summary="Health check")
def root():
    """Health check endpoint."""
    return {"status": "ok", "name": "TaskMate AI", "version": "1.0.0"}


@app.post("/reset", summary="Reset the environment")
def reset() -> Dict[str, Any]:
    """
    Reset the environment to the beginning of a new episode.
    Returns the first Observation.
    """
    obs = env.reset()
    return obs.model_dump()


@app.post("/step", summary="Take a step in the environment")
def step(action: Action) -> Dict[str, Any]:
    """
    Submit an action and get back the next observation, reward, done flag, and info.
    """
    next_obs, reward, done, info = env.step(action)
    return {
        "observation": next_obs.model_dump() if next_obs else None,
        "reward": reward.model_dump(),
        "done": done,
        "info": info,
    }


@app.get("/state", summary="Get current environment state")
def state() -> Dict[str, Any]:
    """
    Returns the full internal state of the environment.
    Useful for debugging and monitoring.
    """
    return env.state()
