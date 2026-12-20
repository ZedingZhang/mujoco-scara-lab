"""SmolVLM four-token action policy. No text parsing or scene metadata in forward()."""

import os
from pathlib import Path

import torch
from peft import PeftModel
from PIL import Image
from transformers import AutoProcessor, Idefics3ForConditionalGeneration

import vla_cell as cell

REPO = "HuggingFaceTB/SmolVLM-256M-Instruct"
REVISION = "d039ab0d4b9311b617e8ffec1d06c8464364aeb3"
DEFAULT = cell.p.ROOT / ".venv/smolvlm"
TYPE = torch.bfloat16
QUESTION = " A: top left, B: top right, C: bottom left, D: bottom right. Which position? Answer with a letter."


def load(adapter=False, trainable=False):
    if not torch.cuda.is_available():
        raise RuntimeError("Use the CUDA environment for this benchmark")
    path = Path(os.getenv("SMOLVLM_PATH", DEFAULT))
    if not (path / "model.safetensors").is_file():
        from huggingface_hub import snapshot_download

        snapshot_download(
            REPO,
            revision=REVISION,
            local_dir=path,
            allow_patterns=["*.json", "*.txt", "model.safetensors"],
            ignore_patterns=["*/**"],
        )
    processor = AutoProcessor.from_pretrained(path, do_image_splitting=False, use_fast=False)
    net = (
        Idefics3ForConditionalGeneration.from_pretrained(
            path, torch_dtype=TYPE, attn_implementation="sdpa"
        )
        .to("cuda")
        .eval()
    )
    net.requires_grad_(False)
    if adapter:
        net.model.text_model = PeftModel.from_pretrained(
            net.model.text_model,
            cell.OUT / (adapter if isinstance(adapter, str) else "adapter"),
            is_trainable=trainable,
        ).eval()
    return processor, net


@torch.no_grad()
def encode(processor, net, images):
    feats = []
    for start in range(0, len(images), 8):
        data = processor.image_processor(
            images=[[Image.fromarray(x)] for x in images[start : start + 8]],
            return_tensors="pt",
            do_image_splitting=False,
        )
        feats.append(
            net.get_image_features(
                data.pixel_values.to("cuda", TYPE), data.pixel_attention_mask.cuda()
            )
        )
    return torch.cat(feats)


def tokens(processor, instructions):
    # Only the processor's constant 64 image placeholders are needed here.
    ids = {}
    for instruction in dict.fromkeys(instructions):
        content = [{"type": "image"}, {"type": "text", "text": instruction + QUESTION}]
        prompt = processor.apply_chat_template(
            [{"role": "user", "content": content}], add_generation_prompt=True, tokenize=False
        )
        data = processor(images=[Image.new("RGB", (320, 320))], text=[prompt], return_tensors="pt")
        ids[instruction] = data.input_ids[0]
    length = max(map(len, ids.values()))
    batch = torch.full(
        (len(instructions), length), processor.tokenizer.pad_token_id, dtype=torch.long
    )
    mask = torch.zeros_like(batch)
    for i, instruction in enumerate(instructions):
        text = ids[instruction]
        batch[i, : len(text)] = text
        mask[i, : len(text)] = 1
    return batch.cuda(), mask.cuda()


def vocabulary(processor, net):
    ids = [processor.tokenizer.encode(" " + c, add_special_tokens=False) for c in cell.LETTERS]
    if [len(x) for x in ids] != [1] * 4:
        raise ValueError("Expected four single-token actions")
    return net.lm_head.weight[[x[0] for x in ids]].float().detach()


def forward(net, features, ids, mask):
    h = net.model(
        image_hidden_states=features, input_ids=ids, attention_mask=mask, use_cache=False
    ).last_hidden_state
    return h[torch.arange(len(h), device=h.device), mask.sum(1) - 1].float()


def model_card(name):
    """Replace the default PEFT placeholder card after a training run."""
    import json

    root = cell.OUT / name
    cfg = root / "adapter_config.json"
    params = json.loads(cfg.read_text())
    params["base_model_name_or_path"] = REPO
    params["revision"] = REVISION
    cfg.write_text(json.dumps(params, indent=2) + "\n")
    stage = (
        "Single-color instructions"
        if name == "adapter"
        else "Single-color and distractor instructions"
    )
    if name == "bilingual":
        stage = "Chinese and English instructions"
    card = f"""---
base_model: {REPO}
library_name: peft
tags:
- lora
- robotics
---

# Four-socket placement · {stage}

This adapter targets the **text decoder** of [SmolVLM-256M-Instruct](https://huggingface.co/{REPO}/tree/{REVISION}). Load it on `model.model.text_model` with [vla_model.py](../../vla_model.py). A single RGB observation and a task instruction select one of four Cartesian placement primitives. Outputs are restricted to four next tokens in a fixed order.

The demonstrations are generated in MuJoCo from one simulated SCARA station. Training prompts, held-out layouts, cross-platform tests, language failures and limitations are described in the [experiment report](../../README.md#week13). This system assumes all four colors are present and has no abstain action. It is for simulation only.
"""
    (root / "README.md").write_text(card)
