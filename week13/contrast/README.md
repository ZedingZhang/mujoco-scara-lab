---
base_model: HuggingFaceTB/SmolVLM-256M-Instruct
library_name: peft
tags:
- lora
- robotics
---

# Four-socket placement · Single-color and distractor instructions

This adapter targets the **text decoder** of [SmolVLM-256M-Instruct](https://huggingface.co/HuggingFaceTB/SmolVLM-256M-Instruct/tree/d039ab0d4b9311b617e8ffec1d06c8464364aeb3). Load it on `model.model.text_model` with [vla_model.py](../../vla_model.py). A single RGB observation and an English instruction select one of four Cartesian placement primitives. Outputs are restricted to four next tokens in a fixed order.

The demonstrations are generated in MuJoCo from one simulated SCARA station. Training prompts, held-out layouts, cross-platform tests, language failures and limitations are described in the [experiment report](../../README.md#week13). This system assumes all four colors are present and has no abstain action. It is for simulation only.
