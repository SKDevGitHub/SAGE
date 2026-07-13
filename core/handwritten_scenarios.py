from schema import (
    ObjectState, RobotState, WorldState, Predicate,
    SubTask, Plan, ExecutionTrace,
    preconditions_satisfied, effect_already_true,
)
 
 

# Scenario A: baseline, full scene, plan not yet executed
 
def scenario_a_baseline() -> tuple[WorldState, Plan]:
    state = WorldState(
        timestep=0,
        objects=[
            ObjectState(id="dish_1", category="plate", location="counter"),
            ObjectState(id="dish_2", category="plate", location="counter"),
            ObjectState(id="dish_3", category="plate", location="counter"),
            ObjectState(id="dish_4", category="plate", location="counter"),
        ],
        robot_state=RobotState(at_location="counter"),
        source="synthetic",
    )
 
    def place_task(i: int) -> SubTask:
        return SubTask(
            id=f"place_dish_{i}",
            action="place",
            args={"object": f"dish_{i}", "location": "cabinet"},
            preconditions=[
                Predicate(name="holding", args=[f"dish_{i}"]),
            ],
            effects=[
                Predicate(name="at", args=[f"dish_{i}", "cabinet"]),
                Predicate(name="empty_gripper", args=[]),
            ],
        )
 
    def pick_task(i: int) -> SubTask:
        return SubTask(
            id=f"pick_dish_{i}",
            action="pick",
            args={"object": f"dish_{i}"},
            preconditions=[
                Predicate(name="at", args=[f"dish_{i}", "counter"]),
                Predicate(name="graspable", args=[f"dish_{i}"]),
                Predicate(name="empty_gripper", args=[]),
            ],
            effects=[Predicate(name="holding", args=[f"dish_{i}"])],
        )
 
    subtasks = []
    for i in range(1, 5):
        pick = pick_task(i)
        place = place_task(i)
        place.depends_on = [pick.id]
        subtasks += [pick, place]
 
    plan = Plan(goal="put the dishes away", subtasks=subtasks)
    return state, plan
 
 
# ---------------------------------------------------------------------------
# Scenario B: the motivating case -- partial execution + perturbation
# ---------------------------------------------------------------------------
 
def scenario_b_partial_failure_perturbed() -> tuple[ExecutionTrace, WorldState]:
    """
    Ground truth story: robot picked/placed dish_1 and dish_2 successfully.
    It picked up dish_3, but the observation now shows dish_3 fallen on the
    floor (dropped mid-transport) -- this is the `interrupted` subtask.
    dish_4 was never touched and is still on the counter.
 
    This is fed to the planner as (goal, trace) + the new perturbed
    WorldState, in place of the original Scenario A state.
    """
    _, base_plan = scenario_a_baseline()
 
    completed = [base_plan.by_id("pick_dish_1"), base_plan.by_id("place_dish_1"),
                 base_plan.by_id("pick_dish_2"), base_plan.by_id("place_dish_2")]
    for st in completed:
        st.status = "done"
 
    interrupted = base_plan.by_id("place_dish_3")
    interrupted.status = "in_progress"
 
    perturbed_state = WorldState(
        timestep=5,
        objects=[
            ObjectState(id="dish_1", category="plate", location="cabinet"),
            ObjectState(id="dish_2", category="plate", location="cabinet"),
            ObjectState(id="dish_3", category="plate", location="floor", status="fallen"),
            ObjectState(id="dish_4", category="plate", location="counter"),
        ],
        robot_state=RobotState(at_location="counter", holding=None),
        source="synthetic",
    )
 
    trace = ExecutionTrace(
        goal="put the dishes away",
        completed=completed,
        interrupted=interrupted,
        failed=[],
        world_state_at_failure=perturbed_state,
    )
    return trace, perturbed_state
 
 
# ---------------------------------------------------------------------------
# Scenario C: order-dependent task -- clear table, THEN wipe it
# ---------------------------------------------------------------------------
 
def scenario_c_order_dependent() -> tuple[WorldState, Plan]:
    state = WorldState(
        timestep=0,
        objects=[
            ObjectState(id="cup_1", category="cup", location="table"),
            ObjectState(id="crumbs_1", category="debris", location="table", graspable=False),
        ],
        robot_state=RobotState(at_location="table"),
        source="synthetic",
    )
 
    clear = SubTask(
        id="clear_cup",
        action="pick",
        args={"object": "cup_1"},
        preconditions=[Predicate(name="at", args=["cup_1", "table"])],
        effects=[Predicate(name="holding", args=["cup_1"])],
    )
    stow = SubTask(
        id="stow_cup",
        action="place",
        args={"object": "cup_1", "location": "sink"},
        preconditions=[Predicate(name="holding", args=["cup_1"])],
        effects=[Predicate(name="at", args=["cup_1", "sink"]), Predicate(name="empty_gripper", args=[])],
        depends_on=["clear_cup"],
    )
    wipe = SubTask(
        id="wipe_table",
        action="wipe",
        args={"surface": "table"},
        # The interesting precondition: table must be clear of the cup first.
        # This is what a naive re-decomposition could violate after a
        # perturbation (e.g. planner re-inserts "wipe" before "stow" because
        # it lost track of ordering).
        preconditions=[Predicate(name="at", args=["cup_1", "sink"])],
        effects=[Predicate(name="status", args=["table", "clean"])],
        depends_on=["stow_cup"],
    )
 
    plan = Plan(goal="clear and wipe the table", subtasks=[clear, stow, wipe])
    return state, plan
 
 
# ---------------------------------------------------------------------------
# Sanity checks -- prove the schema supports programmatic checking
# ---------------------------------------------------------------------------
 
if __name__ == "__main__":
    print("--- Scenario A: baseline ---")
    state_a, plan_a = scenario_a_baseline()
    pick_1 = plan_a.by_id("pick_dish_1")
    ok, unmet = preconditions_satisfied(pick_1, state_a)
    print(f"pick_dish_1 preconditions satisfied at t=0? {ok} (unmet: {unmet})")
 
    print("\n--- Scenario B: partial failure + perturbation ---")
    trace_b, state_b = scenario_b_partial_failure_perturbed()
    print(f"completed subtask ids: {trace_b.completed_ids()}")
    print(f"interrupted subtask: {trace_b.interrupted.id} (status={trace_b.interrupted.status})")
 
    # Key check: is the *original* next step (place_dish_3) now valid,
    # invalid, or redundant given the perturbed state?
    _, base_plan = scenario_a_baseline()
    place_3 = base_plan.by_id("place_dish_3")
    ok3, unmet3 = preconditions_satisfied(place_3, state_b)
    print(f"original next step 'place_dish_3' still valid against perturbed state? {ok3} (unmet: {unmet3})")
    # Expected: False, because robot is not holding dish_3 anymore (it fell) --
    # this is exactly the incoherence a naive replanner might miss.
 
    pick_3 = base_plan.by_id("pick_dish_3")
    ok3b, unmet3b = preconditions_satisfied(pick_3, state_b)
    print(f"'pick_dish_3' valid against perturbed state? {ok3b} (unmet: {unmet3b})")
    # Expected: False too -- dish_3 is on the floor, not the counter, and its
    # status is 'fallen'. A *correct* revised plan needs a new action entirely
    # (e.g. "pick_from_floor" or a recovery subtask), which the original plan
    # never had. This is the sharpest test case for "does the planner produce
    # a genuinely new coherent subtask, or does it just retry the old one."
 
    place_4 = base_plan.by_id("pick_dish_4")
    redundant4 = effect_already_true(place_4, state_b)
    print(f"is 'pick_dish_4' redundant given perturbed state? {redundant4}")
    # Expected: False -- dish_4 untouched, this one's still needed as-is.
 
    print("\n--- Scenario C: order-dependent task ---")
    state_c, plan_c = scenario_c_order_dependent()
    wipe = plan_c.by_id("wipe_table")
    ok_c, unmet_c = preconditions_satisfied(wipe, state_c)
    print(f"'wipe_table' satisfied at t=0 (before stow_cup runs)? {ok_c} (unmet: {unmet_c})")
