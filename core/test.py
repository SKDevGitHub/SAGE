# run_pipeline_test.py
from sage.core.agent import SAGEAgent
from handwritten_scenarios import scenario_b_partial_failure_perturbed

def test_replanning_pipeline():
    agent = SAGEAgent()
    
    # 1. Grab your mock failure data
    trace, perturbed_state = scenario_b_partial_failure_perturbed()
    
    print(f"Testing SAGE recovery logic for interrupted subtask: {trace.interrupted.id}")
    
    # Mock image bytes since we're testing code structure, not the physical VLM yet
    mock_image = b"fake_image_bytes" 
    
    # 2. Trigger the replan code path
    try:
        new_plan = agent.replan_on_failure(trace, mock_image)
        print("\n🎉 Success! VLM successfully compiled with your schema framework.")
        print(f"New Goal: {new_plan.goal}")
        print(f"Number of recovery steps generated: {len(new_plan.subtasks)}")
    except Exception as e:
        print(f"❌ Schema parsing error: {e}")

if __name__ == "__main__":
    test_replanning_pipeline()
