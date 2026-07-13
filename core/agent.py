import json
import torch
from transformers import AutoProcessor, AutoModelForMultimodalLM
from pydantic import ValidationError
from schema import Plan, ExecutionTrace, WorldState


class SAGEAgent:
    def __init__(self, model_id: str = "Qwen/Qwen2.5-VL-7B-Instruct"):
        print(f"Loading {model_id} onto GPU...")
        self.processor = AutoProcessor.from_pretrained(model_id)
        self.model = AutoModelForMultimodalLM.from_pretrained(
            model_id,
            torch_dtype=torch.bfloat16,
            device_map="auto",
        )

        self.action_vocab = (
            "1. 'pick' (args: object, location='counter')\n"
            "2. 'place' (args: object, location='cabinet')\n"
            "3. 'pick_from_floor' (args: object) -> Effects: holding(object), removes fallen status.\n"
            "4. 'navigate' (args: location)"
        )

        self.base_instruction = (
            "You are SAGE (Semantic Agent for Goal Decomposition and Execution). "
            "Your output must be a single, valid JSON object that strictly adheres to the requested schema. "
            "Do not include markdown code block formatting (like ```json), commentary, or extra text.\n\n"
            f"You are allowed to use ONLY the following action primitive vocabulary for the Unitree G1:\n{self.action_vocab}\n\n"
            "Output only the raw JSON string matching the keys: 'goal' and 'subtasks'."
        )

    # ------------------------------------------------------------------
    # Shared generation + parsing, with retry-on-validation-failure.
    # Both decompose() and replan_on_failure() funnel through this so
    # they get identical reliability behavior and identical logging.
    # ------------------------------------------------------------------
    def _generate_plan(self, prompt: str, max_retries: int = 2) -> tuple[Plan, str]:
        """Returns (validated Plan, raw_response_text_from_final_attempt)."""
        last_error = None
        current_prompt = prompt

        for attempt in range(max_retries + 1):
            messages = [{"role": "user", "content": [{"type": "text", "text": current_prompt}]}]

            inputs = self.processor.apply_chat_template(
                messages,
                add_generation_prompt=True,
                tokenize=True,
                return_dict=True,
                return_tensors="pt",
            ).to(self.model.device)

            with torch.no_grad():
                outputs = self.model.generate(
                    **inputs,
                    max_new_tokens=1024,
                    do_sample=False,       # greedy for now -- see note below re: sampling ablation
                    # do_sample=True, temperature=0.1,  # <- flip to this for sampling-variance runs
                )

            generated_ids = outputs[0][inputs["input_ids"].shape[-1]:]
            response_text = self.processor.decode(generated_ids, skip_special_tokens=True).strip()

            if response_text.startswith("```"):
                response_text = response_text.split("```")[1]
                if response_text.startswith("json"):
                    response_text = response_text[4:]
            response_text = response_text.strip()

            try:
                plan = Plan.model_validate_json(response_text)
                return plan, response_text
            except (ValidationError, json.JSONDecodeError) as e:
                last_error = e
                print(f"[SAGEAgent] Validation failed on attempt {attempt + 1}/{max_retries + 1}: {e}")
                # Feed the error back to the model for self-correction
                current_prompt = (
                    f"{prompt}\n\n"
                    f"Your previous response was invalid: {last_error}\n"
                    f"Your previous raw output was:\n{response_text}\n\n"
                    f"Fix it. Output ONLY the corrected raw JSON, nothing else."
                )

        raise RuntimeError(f"Failed to obtain a valid Plan after {max_retries + 1} attempts. Last error: {last_error}")

    # ------------------------------------------------------------------
    # decompose(): fresh goal + current WorldState -> initial Plan.
    # Used for Scenario A (fresh decomposition) AND as the scratch_replan
    # baseline (called with the perturbed WorldState, goal only, no trace).
    # ------------------------------------------------------------------
    def decompose(self, goal: str, world_state: WorldState) -> tuple[Plan, str]:
        schema_blueprint = json.dumps(Plan.model_json_schema(), indent=2)
        prompt = f"""
        {self.base_instruction}

        Target JSON Schema Definition:
        {schema_blueprint}

        Goal: "{goal}"

        Current World State:
        {world_state.model_dump_json(indent=2)}

        Decompose the goal into a complete, ordered sequence of subtasks that
        achieves it from the current world state. Use `depends_on` to encode
        any ordering constraints between subtasks.
        """
        return self._generate_plan(prompt)

    # ------------------------------------------------------------------
    # replan_on_failure(): goal + ExecutionTrace (completed/interrupted/failed
    # + perturbed WorldState) -> revised Plan for the REMAINING work only.
    # ------------------------------------------------------------------
    def replan_on_failure(self, trace: ExecutionTrace) -> tuple[Plan, str]:
        schema_blueprint = json.dumps(Plan.model_json_schema(), indent=2)
        prompt = f"""
        {self.base_instruction}

        Target JSON Schema Definition:
        {schema_blueprint}

        An execution perturbation occurred! Here is the failure history (Execution Trace):
        {trace.model_dump_json(indent=2)}

        CRITICAL REPLANNING RULES:
        1. The 'subtasks' array must contain EVERY remaining action still needed
           to fully achieve the goal "{trace.goal}" from the current state --
           this includes both recovering from the interrupted/failed subtask
           AND any subtasks that were never started yet. Do not omit pending
           work that has nothing to do with the failure.
        2. Do NOT include subtasks already in `completed`.
        3. Ground your actions strictly in `world_state_at_failure`. If an
           object's status is 'fallen' or its location is 'floor', a standard
           'pick' action (which expects location='counter') is invalid -- use
           'pick_from_floor' instead.

        Analyze what went wrong. Generate a complete revised recovery Plan
        object covering ALL remaining work, not just the immediate failure.
        """
        return self._generate_plan(prompt)
