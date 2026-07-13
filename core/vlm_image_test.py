# vlm_image_test.py
import os
import sys
from agent import SAGEAgent
from handwritten_scenarios import scenario_b_partial_failure_perturbed

def test_multimodal_replanning():
    print("==================================================")
    print("🤖 [SAGE VLM IMAGE TEST] Running Multimodal Loop...")
    print("==================================================")
    
    agent = SAGEAgent()
    trace, _ = scenario_b_partial_failure_perturbed()
    
    # Create a dummy image if you don't have one handy yet
    image_path = "test_scene.jpg"
    if not os.path.exists(image_path):
        from PIL import Image
        img = Image.new('RGB', (640, 480), color = (73, 109, 137))
        img.save(image_path)
        print(f"⚠️ Created a dummy placeholder image at {image_path}. Replace this with a real scene image later!")

    print("\n[STEP 1] Forwarding history trace AND image matrix to Qwen 2.5 VL...")
    try:
        revised_plan = agent.replan_on_failure(trace, image_path)
        print("\n==================================================")
        print("🎉 [SUCCESS] Multimodal parsing completed!")
        print("==================================================")
        print(f"Goal: {revised_plan.goal}")
        for subtask in revised_plan.subtasks:
            print(f"  - Action: {subtask.action} | Args: {subtask.args}")
    except Exception as e:
        print(f"\n❌ Error processing image pipeline: {e}")

if __name__ == "__main__":
    test_multimodal_replanning()
