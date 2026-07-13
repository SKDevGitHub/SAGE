# Replanning Robustness Experiment for Unitree G1 Task Decomposition

## Overview
This codebase implements an experiment to test stateful replanning in a VLM-based task decomposition system.
Focus: Given partial execution and perturbed observations, does the planner produce coherent revised plans?

## Setup
1. Install dependencies (if not present): torch, transformers, Pillow, etc.
2. Download a VLM like LLaVA or Qwen-VL.
3. Prepare initial scene images in `data/`.

## Structure
- `src/`: Core code
- `data/`: Images and scenes
- `configs/`: Experiment configs
- `eval/`: Evaluation metrics

## Running Experiments
```bash
cd /path/to/robot_replanning
python scripts/run_experiment.py
