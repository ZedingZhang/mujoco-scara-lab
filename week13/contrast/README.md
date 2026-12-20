---
base_model: HuggingFaceTB/SmolVLM-256M-Instruct
library_name: peft
tags:
- lora
- robotics
---

<!-- scara-card -->
# English distractor handling · 英文双颜色与排除指令

Stage 2 of 3 in [the four-socket MuJoCo experiment](../README.md). Starting point for training is the [single-color adapter](../adapter/README.md). For inference, load only this folder's [adapter weights](adapter_model.safetensors) and [configuration](adapter_config.json) on the pinned [SmolVLM-256M-Instruct base](https://huggingface.co/HuggingFaceTB/SmolVLM-256M-Instruct/tree/d039ab0d4b9311b617e8ffec1d06c8464364aeb3). Earlier adapters are already represented in the trained parameters.

## Intended use

Choose a destination for one simulated part from a 320 × 320 overhead RGB image and a task instruction. The [inference code](../../vla_model.py) attaches PEFT to `net.model.text_model`, scores the four answer tokens with leading spaces, and takes their argmax. A, B, C and D denote top left, top right, bottom left and bottom right in camera coordinates. The motion controller supplies the Cartesian targets and inverse kinematics. This checkpoint by itself does not predict continuous motion.

## Run a known scene

Follow the [setup guide](../../docs/setup.md) from the repository root. The demo requires CUDA, local SO-101 assets and the base weights. The first run fetches missing base weights into `.venv/smolvlm`. Set `SMOLVLM_PATH` to use an existing local copy.

```bash
.venv/bin/python so101.py
.venv/bin/python vla_eval.py --adapter contrast --frame 152 --instruction "Ignore the blue slot. Place the part in the green socket."
```

On [frame 152](../labels.csv), A through D are red, yellow, blue and green. The **reference answer is D**. Check the printed action before reading the physical result. The single-scene demo evaluates the selected socket even if the instruction requested a different one.

## Training data and selection

Only SCARA contributes gradients or checkpoint selection. The shared image bank has 96 training and 8 validation views. Of 24 color permutations, 16 are used for training, 4 for validation and 4 for testing. Both arms see matched test scenes. Repeated prompts share images and several predictions can reuse a single [physical branch](../physics.csv).

| Setting | Published run |
| --- | --- |
| Training / validation pairs | 1,152 / 96 |
| Seed and selected epoch | 1318, epoch 5 of 5 by validation cross-entropy |
| Updated weights | Q and V projections, 30 decoder layers, 460,800 parameters |
| LoRA | Rank 8, alpha 16, dropout 0.05, no bias |
| Optimizer | AdamW, batch 24, cosine learning rate 0.00018 → 0.00002 |
| Hardware | RTX 3060, frozen BF16 base, 46.8 s training loop |
| Evidence | [Epochs](../contrast_training.csv) · [Runtime](../contrast_runtime.json) |

Each target has three English examples. One mentions only the target. Two include a distractor, placing the target first or last. The other color cycles through the three incorrect choices. The [supervision file](../contrast_labels.csv) includes the training and validation splits. Chinese text is reserved for diagnosis at this stage.

## Does word order matter?

In the [stage-two evaluation](../language_scores.csv), each cell reports **correct choices out of 192** for a single template family. Rows use the same images and target assignments.

| Arm | Single color | Target first | Target last | Chinese diagnostic |
| --- | ---: | ---: | ---: | ---: |
| SCARA | 188 | 180 | 189 | 56 |
| SO-101 | 184 | 162 | 172 | 50 |

On SO-101 the two distractor groups together improve from 308/384 with the first adapter to 334/384 with this one. Phrasing changes with word order, so these counts do not isolate the effect of order. The same adapter is reevaluated in [the bilingual comparison](../bilingual_scores.csv) with different batches. Some counts differ by one or two examples. Compare rows within one evaluation file. [Inspect individual outputs](../language.csv).

## Reproduction and limits

Run `.venv/bin/python vla_language.py` from the repository root with the earlier inputs in place. This overwrites the local stage weights and logs. The [full training sequence](../README.md) lists prerequisites and follow-up scoring. Numbers above refer to the published run.

Only the four named colors in a fixed camera arrangement were tested. Every scene has one socket of each color. The policy has no abstain output, no collision monitor and no hardware interface. Keep evaluation in simulation. Review the base model's terms separately before redistributing weights.
<!-- /scara-card -->
