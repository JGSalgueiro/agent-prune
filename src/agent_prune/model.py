from typing import Any, Callable

from pydantic import BaseModel, ConfigDict, Field


class ToolCall(BaseModel):
    name: str
    args: dict = Field(default_factory=dict)


class Trajectory(BaseModel):
    tool_calls: list[ToolCall] = Field(default_factory=list)
    steps: int = 0
    tokens: int = 0
    output: str = ""


class Tool(BaseModel):
    name: str
    payload: Any = None


class Task(BaseModel):
    model_config = ConfigDict(arbitrary_types_allowed=True)
    id: str
    prompt: str
    success_check: Callable[[Trajectory], bool] | None = Field(default=None, exclude=True)
