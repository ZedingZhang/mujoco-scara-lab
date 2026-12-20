---
base_model: HuggingFaceTB/SmolVLM-256M-Instruct
library_name: peft
tags:
- lora
- robotics
---

<!-- scara-card -->
# English color grounding · 英文单色选槽

Stage 1 of 3 in [the four-socket MuJoCo experiment](../README.md). Starting point for training is the base SmolVLM. For inference, load only this folder's [adapter weights](adapter_model.safetensors) and [configuration](adapter_config.json) on the pinned [SmolVLM-256M-Instruct base](https://huggingface.co/HuggingFaceTB/SmolVLM-256M-Instruct/tree/d039ab0d4b9311b617e8ffec1d06c8464364aeb3).

## Intended use

Choose a destination for one simulated part from a 320 × 320 overhead RGB image and a task instruction. The [inference code](../../vla_model.py) attaches PEFT to `net.model.text_model`, scores the four answer tokens with leading spaces, and takes their argmax. A, B, C and D denote top left, top right, bottom left and bottom right in camera coordinates. The motion controller supplies the Cartesian targets and inverse kinematics. This checkpoint by itself does not predict continuous motion.

## Run a known scene

Follow the [setup guide](../../docs/setup.md) from the repository root. The demo requires CUDA, local SO-101 assets and the base weights. The first run fetches missing base weights into `.venv/smolvlm`. Set `SMOLVLM_PATH` to use an existing local copy.

```bash
.venv/bin/python so101.py
.venv/bin/python vla_eval.py --adapter adapter --frame 152 --instruction "Place the part in the blue socket."
```

On [frame 152](../labels.csv), A through D are red, yellow, blue and green. The **reference answer is C**. Check the printed action before reading the physical result. The single-scene demo evaluates the selected socket even if the instruction requested a different one.

## Training data and selection

Only SCARA contributes gradients or checkpoint selection. The shared image bank has 96 training and 8 validation views. Of 24 color permutations, 16 are used for training, 4 for validation and 4 for testing. Both arms see matched test scenes. Repeated prompts share images and several predictions can reuse a single [physical branch](../physics.csv).

| Setting | Published run |
| --- | --- |
| Training / validation pairs | 768 / 64 |
| Seed and selected epoch | 1317, epoch 6 of 12 by validation cross-entropy |
| Updated weights | Q and V projections, 30 decoder layers, 460,800 parameters |
| LoRA | Rank 8, alpha 16, dropout 0.05, no bias |
| Optimizer | AdamW, batch 24, cosine learning rate 0.00045 → 0.00003 |
| Hardware | RTX 3060, frozen BF16 base, 67.2 s training loop |
| Evidence | [Epochs](../training.csv) · [Runtime](../runtime.json) |

Every training image supplies four targets in two English phrasings. The two prompts ask for a socket or a fixture by color. Use this checkpoint for the single-color baseline and the modality ablations. To initialize the next language experiment, use this adapter as the **trainable** starting point in [vla_language.py](../../vla_language.py).

## What did it learn?

The [primary scores](../scores.csv) use 48 test images per arm, four targets per image and three phrasings per target. Each set fixes the image and phrasing, then tests all four target colors.

| Simulated arm | Correct choice | Stable in requested socket | All four choices right |
| --- | ---: | ---: | ---: |
| SCARA | 552/576 | 540/576 | 120/144 |
| SO-101 | 532/576 | 532/576 | 105/144 |

With a gray image or a color-free prompt the model selects correctly on 144/576 requests for each arm. The frozen linear probe reaches 305/576 stable placements on SCARA and 256/576 on SO-101. See [per-request predictions](../predictions.csv) for the gap between choosing the destination and completing the move. Accuracy on multi-color or Chinese prompts should be evaluated separately.

## Reproduction and limits

Run `.venv/bin/python vla_train.py` from the repository root with the earlier inputs in place. This overwrites the local stage weights and logs. The [full training sequence](../README.md) lists prerequisites and follow-up scoring. Numbers above refer to the published run.

Only the four named colors in a fixed camera arrangement were tested. Every scene has one socket of each color. The policy has no abstain output, no collision monitor and no hardware interface. Keep evaluation in simulation. Review the base model's terms separately before redistributing weights.
<!-- /scara-card -->
