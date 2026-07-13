from agent import SAGEAgent
from schema import preconditions_satisfied
from handwritten_scenarios import scenario_b_partial_failure_perturbed


def test_vlm_replanning():
    print("==================================================")
    print("🤖 [SAGE VLM TEST] Initializing Qwen 2.5 VL Agent...")
    print("==================================================")

    # Initialize our agent pointing to our local Ollama Qwen instance
    agent = SAGEAgent(model_id="Qwen/Qwen2.5-VL-7B-Instruct")

    # 1. Grab our programmatic failure trace from your scenarios file
    trace, perturbed_state = scenario_b_partial_failure_perturbed()

    print(f"\n[STEP 1] Extraction Successful.")
    print(f" -> Interrupted Task: {trace.interrupted.id}")
    print(f" -> Current Perturbed Object State: dish_3 is 'fallen' on 'floor'")

    print("\n[STEP 2] Sending failure history context to local VLM...")
    print("          Waiting for structured response format...")

    try:
        # 2. Ask Qwen to fix the plan based on the trace history.
        # agent.replan_on_failure now returns (Plan, raw_response_text).
        revised_plan, raw_output = agent.replan_on_failure(trace)

        print("\n==================================================")
        print("🎉 [VLM SUCCESS] Qwen compiled a valid Plan Schema!")
        print("==================================================")

        # Always print the raw text -- this is your ground truth artifact.
        # Keep this on while you're still investigating the dish_4 question;
        # once the prompt is stable you can gate it behind a --verbose flag.
        print("\n[RAW MODEL OUTPUT]")
        print(raw_output)

        print(f"\nGoal: {revised_plan.goal}")
        print("\nGenerated Subtasks Sequence:")

        # 3. Print out the subtasks the VLM came up with
        for subtask in revised_plan.subtasks:
            print(f"  - ID: {subtask.id} | Action: {subtask.action} | Status: {subtask.status}")
            print(f"    Preconditions: {[str(p) for p in subtask.preconditions]}")
            print(f"    Effects: {[str(e) for e in subtask.effects]}")
            print(f"    Depends On: {subtask.depends_on}\n")

        # 4. Explicit check: did the revised plan account for dish_4, which
        # was never touched and still needs picking/placing? This is the
        # "drift" failure mode we're specifically watching for.
        subtask_ids = {st.id for st in revised_plan.subtasks}
        mentions_dish_4 = any("dish_4" in st.id or st.args.get("object") == "dish_4"
                               for st in revised_plan.subtasks)
        print("--------------------------------------------------")
        print(f"🔍 [DRIFT CHECK] Does the revised plan account for untouched dish_4? {mentions_dish_4}")
        if not mentions_dish_4:
            print("    ⚠️  dish_4 was never mentioned in the revised plan. Either the prompt")
            print("       scoped it out on purpose, or the model dropped pending work.")
            print("       Log this trial's raw_output verbatim before iterating further.")

        # 5. Programmatically test the VLM's first new step against reality!
        if revised_plan.subtasks:
            next_step = revised_plan.subtasks[0]
            satisfied, unmet = preconditions_satisfied(next_step, perturbed_state)
            print("--------------------------------------------------")
            print(f"🛠️ [LOGIC CHECK] Is the VLM's first recovery step valid? {satisfied}")
            if not satisfied:
                print(f"    Unmet conditions: {[str(p) for p in unmet]}")
                print("    (Note: The VLM might need an explicit recovery predicate library layout.)")
            else:
                print("    ✅ Excellent! The VLM output a physically executable recovery action.")

    except Exception as e:
        print(f"\n❌ [VLM ERROR] Failed to query or parse model response.")
        print(f"Error details: {e}")
        print("\nEnsure Ollama is running (`ollama serve`) and the model is pulled (`ollama pull qwen2.5vl:7b`).")


if __name__ == "__main__":
    test_vlm_replanning()
