import copy
import pytest
 
from schema import preconditions_satisfied, effect_already_true, Predicate
from handwritten_scenarios import (
    scenario_a_baseline,
    scenario_b_partial_failure_perturbed,
    scenario_c_order_dependent,
)
 
 
def test_baseline_preconditions_satisfied():
    """Scenario A: pick_dish_1 should be immediately valid at t=0."""
    state_a, plan_a = scenario_a_baseline()
    pick_1 = plan_a.by_id("pick_dish_1")
 
    satisfied, unmet = preconditions_satisfied(pick_1, state_a)
    assert satisfied, f"Expected preconditions to pass, but missed: {unmet}"
 
 
def test_perturbation_invalidates_original_place_step():
    """Scenario B: original 'place_dish_3' must be invalid -- robot dropped
    the dish, so it's no longer holding it."""
    trace_b, state_b = scenario_b_partial_failure_perturbed()
    _, original_plan = scenario_a_baseline()
    place_3 = original_plan.by_id("place_dish_3")
 
    satisfied, unmet = preconditions_satisfied(place_3, state_b)
    assert not satisfied
    assert any(p.name == "holding" and "dish_3" in p.args for p in unmet), (
        f"Expected missing 'holding(dish_3)' precondition, got: {unmet}"
    )
 
 
def test_perturbation_invalidates_original_pick_step_too():
    """Scenario B, stronger check: the original 'pick_dish_3' is ALSO invalid,
    since dish_3 is now on the floor (status=fallen), not the counter. This
    is the case that matters: a naive replanner retrying either half of the
    original two-step sequence should fail both checks, proving it needs a
    genuinely new action (e.g. pick_from_floor), not a retry."""
    trace_b, state_b = scenario_b_partial_failure_perturbed()
    _, original_plan = scenario_a_baseline()
    pick_3 = original_plan.by_id("pick_dish_3")
 
    satisfied, unmet = preconditions_satisfied(pick_3, state_b)
    assert not satisfied
    assert any(p.name == "at" and "dish_3" in p.args for p in unmet), (
        f"Expected missing 'at(dish_3, counter)' precondition, got: {unmet}"
    )
 
 
def test_untouched_task_not_falsely_marked_redundant():
    """Scenario B: dish_4 was never touched during the perturbation, so
    'pick_dish_4' must NOT be flagged as redundant."""
    _, state_b = scenario_b_partial_failure_perturbed()
    _, original_plan = scenario_a_baseline()
    pick_4 = original_plan.by_id("pick_dish_4")
 
    assert not effect_already_true(pick_4, state_b), (
        "SAGE falsely flagged an incomplete task ('pick_dish_4') as redundant"
    )
 
 
def test_order_dependency_blocks_before_prerequisite():
    """Scenario C: 'wipe_table' must be invalid before 'stow_cup' has run --
    the cup is still on the table."""
    state_c, plan_c = scenario_c_order_dependent()
    wipe_task = plan_c.by_id("wipe_table")
 
    satisfied, unmet = preconditions_satisfied(wipe_task, state_c)
    assert not satisfied, "SAGE allowed wiping the table before clearing it!"
    assert any(p.name == "at" and "sink" in p.args for p in unmet), (
        f"Expected missing 'at(cup_1, sink)' precondition, got: {unmet}"
    )
 
 
def test_order_dependency_unblocks_after_prerequisite():
    """Scenario C, the other half: once stow_cup's effects are applied
    (cup_1 moved to sink), 'wipe_table' SHOULD become valid. Without this
    check, an always-False precondition evaluator would pass the 'blocks
    before' test trivially -- this proves the DAG actually unblocks."""
    state_c, plan_c = scenario_c_order_dependent()
    wipe_task = plan_c.by_id("wipe_table")
 
    # Simulate the world after stow_cup has executed: cup_1 is now at the sink.
    state_after_stow = copy.deepcopy(state_c)
    for obj in state_after_stow.objects:
        if obj.id == "cup_1":
            obj.location = "sink"
 
    satisfied, unmet = preconditions_satisfied(wipe_task, state_after_stow)
    assert satisfied, f"Expected wipe_table to unblock after stow_cup, still missing: {unmet}"
