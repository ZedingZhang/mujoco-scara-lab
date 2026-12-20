---
base_model: HuggingFaceTB/SmolVLM-256M-Instruct
library_name: peft
tags:
- lora
- robotics
---

<!-- scara-card -->
# Bilingual color grounding · 中英文选槽与干扰色

Stage 3 of 3 in [the four-socket MuJoCo experiment](../README.md). Starting point for training is the [English distractor adapter](../contrast/README.md). For inference, load only this folder's [adapter weights](adapter_model.safetensors) and [configuration](adapter_config.json) on the pinned [SmolVLM-256M-Instruct base](https://huggingface.co/HuggingFaceTB/SmolVLM-256M-Instruct/tree/d039ab0d4b9311b617e8ffec1d06c8464364aeb3). Earlier adapters are already represented in the trained parameters.

## Intended use

Choose a destination for one simulated part from a 320 × 320 overhead RGB image and a task instruction. The [inference code](../../vla_model.py) attaches PEFT to `net.model.text_model`, scores the four answer tokens with leading spaces, and takes their argmax. A, B, C and D denote top left, top right, bottom left and bottom right in camera coordinates. The motion controller supplies the Cartesian targets and inverse kinematics. This checkpoint by itself does not predict continuous motion.

## Run a known scene

Follow the [setup guide](../../docs/setup.md) from the repository root. The demo requires CUDA, local SO-101 assets and the base weights. The first run fetches missing base weights into `.venv/smolvlm`. Set `SMOLVLM_PATH` to use an existing local copy.

```bash
.venv/bin/python so101.py
.venv/bin/python vla_eval.py --adapter bilingual --frame 152 --instruction "把零件送到绿色位置。"
```

On [frame 152](../labels.csv), A through D are red, yellow, blue and green. The **reference answer is D**. Check the printed action before reading the physical result. The single-scene demo evaluates the selected socket even if the instruction requested a different one.

## Training data and selection

Only SCARA contributes gradients or checkpoint selection. The shared image bank has 96 training and 8 validation views. Of 24 color permutations, 16 are used for training, 4 for validation and 4 for testing. Both arms see matched test scenes. Repeated prompts share images and several predictions can reuse a single [physical branch](../physics.csv).

| Setting | Published run |
| --- | --- |
| Training / validation pairs | 2,304 / 192 |
| Seed and selected epoch | 1319, epoch 5 of 5 by validation cross-entropy |
| Updated weights | Q and V projections, 30 decoder layers, 460,800 parameters |
| LoRA | Rank 8, alpha 16, dropout 0.05, no bias |
| Optimizer | AdamW, batch 24, cosine learning rate 0.00018 → 0.00002 |
| Hardware | RTX 3060, frozen BF16 base, 104.9 s training loop |
| Evidence | [Epochs](../bilingual_training.csv) · [Runtime](../bilingual_runtime.json) |

The [training pairs](../bilingual_labels.csv) retain the three English forms. Chinese supervision includes two single-color forms and one form that rejects another color before naming the target. The [continuous policy](../../week14/README.md) and [action chunk policies](../../week15/README.md) reuse this checkpoint without updating its parameters.

## Where does transfer fail?

The [paired evaluation](../bilingual_scores.csv) compares this adapter with the English distractor stage. Each cell counts **correct choices out of 192**. Some prompts share images used for earlier diagnostics.

| Prompt family | SCARA | SO-101 |
| --- | ---: | ---: |
| English single color | 189 | 185 |
| English target first / last | 186 / 188 | 181 / 179 |
| Chinese single color | 179 | 155 |
| New Chinese single-color phrasing | 171 | 167 |
| Chinese target first / last | 97 / 155 | 85 / 143 |

On SO-101 the new Chinese single-color prompt improves from 48 to 167 correct choices. For the Chinese target-first template the model selects correctly only 85 times. On frame 152, “我要绿色那个，不是蓝色的。” requests green at D. The recorded prediction selects blue at C. See the [request-level log](../bilingual.csv). Do not infer reliable negation handling or free-form language competence from these template tests.

## Reproduction and limits

Run `.venv/bin/python vla_language.py --bilingual` from the repository root with the earlier inputs in place. This overwrites the local stage weights and logs. The [full training sequence](../README.md) lists prerequisites and follow-up scoring. Numbers above refer to the published run.

Only the four named colors in a fixed camera arrangement were tested. Every scene has one socket of each color. The policy has no abstain output, no collision monitor and no hardware interface. Keep evaluation in simulation. Review the base model's terms separately before redistributing weights.
<!-- /scara-card -->
