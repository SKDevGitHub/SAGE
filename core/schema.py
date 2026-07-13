from __future__ import annotations
from typing import Literal, Optional
from pydantic import BaseModel, Field

class Predicate(BaseModel):
    name: str
    args: list[str] = Field(default_factory=list)

    def __str__(self) -> str:
        return f"{self.name}({','.join(self.args)})"

    def __hash__(self) -> int: 
        return hash((self.name, tuple(self.args)))

    def __eq__(self, other) -> bool:
        return isinstance(other, Predicate) and self.name == other.name and self.args == other.args

class ObjectState(BaseModel):
    id: str
    category: str
    location: str
    status: Literal["intact", "fallen", "broken", "occluded", "unknown"] = "intact"
    graspable: bool = True

class RobotState(BaseModel):
    holding: Optional[str] = None
    pose: Optional[dict] = None
    at_location: Optional[str] = None

class WorldState(BaseModel):
    timestep: int
    objects: list[ObjectState]
    robot_state: RobotState
    source: Literal["real", "synthetic"]
    
    def to_predicates(self) -> set[Predicate]:
        facts: set[Predicate] = set()
        for obj in self.objects:
            facts.add(Predicate(name="at", args=[obj.id, obj.location]))
            facts.add(Predicate(name="status", args=[obj.id, obj.status]))
            if obj.graspable:
                facts.add(Predicate(name="graspable", args=[obj.id]))
        if self.robot_state.holding:
            facts.add(Predicate(name="holding", args=[self.robot_state.holding]))
        else:
            facts.add(Predicate(name="empty_gripper", args=[]))
        if self.robot_state.at_location:
            facts.add(Predicate(name="robot_at", args=[self.robot_state.at_location]))
        return facts

class SubTask(BaseModel):
    id:str
    action: str
    args: dict
    preconditions: list[Predicate] = Field(default_factory=list)
    effects: list[Predicate] = Field(default_factory=list)
    depends_on: list[str] = Field(default_factory=list)
    status: Literal["pending", "in_progress", "done", "failed"] = "pending"


class Plan(BaseModel):
    goal: str
    subtasks: list[SubTask]

    def by_id(self, subtask_id: str) -> SubTask:
        for st in self.subtasks:
            if st.id == subtask_id:
                return st
        raise KeyError(f"no subtask with id {subtask_id}")

class ExecutionTrace(BaseModel):
    goal: str
    completed: list[SubTask] = Field(default_factory=list)
    interrupted: Optional[SubTask] = None
    failed: list[SubTask] = Field(default_factory = list)
    world_state_at_failure: WorldState

    def completed_ids(self) -> set[str]:
        return {st.id for st in self.completed}

def preconditions_satisfied(subtask: SubTask, state: WorldState) -> tuple[bool, list[Predicate]]:
    facts = state.to_predicates()
    unmet = [p for p in subtask.preconditions if p not in facts]
    return (len(unmet) == 0, unmet)


def effect_already_true(subtask: SubTask, state: WorldState) -> bool:
    facts = state.to_predicates()
    return len(subtask.effects) > 0 and all(e in facts for e in subtask.effects)
