"""
planner.py -- the executive agent. Owns persistent execution state.

Division of responsibility:
  - agent.py    only answers questions ("here's a goal+state, give me a Plan")
  - planner.py  owns the active Plan, tracks what's done/in-progress/failed,
                and self-diagnoses failures by checking whether the subtask
                it most recently dispatched actually achieved its declared
                effects, given a freshly observed WorldState.

This is deliberately NOT tied to any robot. It only consumes WorldState
objects, same as agent.py -- a future monitor.py (real observation -> 
WorldState conversion) or a test scenario (synthetic perturbed WorldState)
both look identical from here.
"""

from __future__ import annotations
from typing import Optional

from schema import Plan, SubTask, WorldState, ExecutionTrace
from agent import SAGEAgent


class SAGEPlanner:
    def __init__(self, agent: SAGEAgent):
        self.agent = agent
        self.goal: Optional[str] = None
        self.plan: Optional[Plan] = None
        self.world_state: Optional[WorldState] = None

        self.completed: list[SubTask] = []
        self.failed: list[SubTask] = []
        self.interrupted: Optional[SubTask] = None
        self.current_subtask: Optional[SubTask] = None   # dispatched, not yet confirmed

        self.raw_llm_log: list[str] = []   # every raw response, for later inspection

    # ------------------------------------------------------------------
    def initialize_plan(self, goal: str, world_state: WorldState) -> Plan:
        """Fresh decomposition. Resets all execution bookkeeping."""
        plan, raw = self.agent.decompose(goal, world_state)
        self.raw_llm_log.append(raw)

        self.goal = goal
        self.plan = plan
        self.world_state = world_state
        self.completed = []
        self.failed = []
        self.interrupted = None
        self.current_subtask = None
        return plan

    # ------------------------------------------------------------------
    def next_subtask(self) -> Optional[SubTask]:
        """First pending subtask whose dependencies are all completed."""
        completed_ids = {st.id for st in self.completed}
        for st in self.plan.subtasks:
            if st.status == "pending" and all(dep in completed_ids for dep in st.depends_on):
                return st
        return None

    def dispatch_next(self) -> Optional[SubTask]:
        """
        Marks the next eligible subtask as in_progress and returns it.
        This is what would actually get sent to the robot/teleop layer.
        Call update_world_state() afterward with a fresh observation to
        confirm whether it succeeded.
        """
        st = self.next_subtask()
        if st is not None:
            st.status = "in_progress"
            self.current_subtask = st
        return st

    def mark_complete(self, subtask_id: str) -> None:
        st = self.plan.by_id(subtask_id)
        st.status = "done"
        if st not in self.completed:
            self.completed.append(st)
        if self.current_subtask is not None and self.current_subtask.id == subtask_id:
            self.current_subtask = None

    # ------------------------------------------------------------------
    def update_world_state(self, new_state: WorldState) -> bool:
        """
        Ingest a fresh observation. If a subtask was dispatched and its
        declared effects now hold in new_state, mark it complete. If it
        doesn't hold, this IS the self-diagnosed failure: mark it
        interrupted and report True so the caller knows to replan().

        Returns True iff a failure was detected this call.
        """
        self.world_state = new_state

        if self.current_subtask is None:
            return False   # nothing was in flight, nothing to check

        if self.detect_failure(self.current_subtask, new_state):
            self.interrupted = self.current_subtask
            self.current_subtask.status = "failed"
            self.current_subtask = None
            return True

        # Effects held -- subtask succeeded quietly.
        self.mark_complete(self.interrupted.id if self.interrupted else self.current_subtask.id)
        return False

    def detect_failure(self, subtask: SubTask, observed_state: WorldState) -> bool:
        """
        A subtask has failed iff at least one of its declared effects does
        NOT hold in the observed WorldState. Pure function of (subtask,
        state) -- reuses the same predicate machinery already validated
        in test_sage_logic.py, just checked against effects instead of
        preconditions.
        """
        facts = observed_state.to_predicates()
        return not all(effect in facts for effect in subtask.effects)

    # ------------------------------------------------------------------
    def build_trace(self) -> ExecutionTrace:
        """Snapshot current execution state as an ExecutionTrace, exactly
        the object format agent.replan_on_failure() expects."""
        return ExecutionTrace(
            goal=self.goal,
            completed=list(self.completed),
            interrupted=self.interrupted,
            failed=list(self.failed),
            world_state_at_failure=self.world_state,
        )

    def replan(self) -> Plan:
        """
        Build a trace from current state, ask the agent for a revised
        plan covering all remaining work, and splice it onto what's
        already completed. Resets `interrupted` since it's now being
        addressed by the new plan.
        """
        trace = self.build_trace()
        revised_subtasks_plan, raw = self.agent.replan_on_failure(trace)
        self.raw_llm_log.append(raw)

        # Completed subtasks are preserved as history; only the remaining
        # work is replaced by whatever the LLM proposed.
        self.plan = Plan(
            goal=self.goal,
            subtasks=list(self.completed) + revised_subtasks_plan.subtasks,
        )
        self.interrupted = None
        return self.plan
