"""Counterfactual distractor instructions and transfer to unseen phrasing."""

import argparse
import json
from collections import defaultdict
from time import perf_counter

import numpy as np
import torch
import torch.nn.functional as F

import vla_cell as c
import vla_model as vm
from study import save
from vla_physics import read

BATCH = 24
EPOCHS = 5
SEED = 1318


def pairs(bilingual=False):
    train, test = [], []
    for r in read("labels"):
        if r["template"] != "0":
            continue
        target = int(r["target"])
        name = r["layout"].split()[target]
        # Cover all three wrong colors evenly, in both orders, without exposing the target index.
        other = c.COLORS[(c.COLORS.index(name) + 1 + int(r["rep"]) % 3) % 4]
        zh = "红绿蓝黄"[c.COLORS.index(name)] + "色"
        avoid = "红绿蓝黄"[c.COLORS.index(other)] + "色"
        if r["split"] in ("train", "val"):
            prompts = [
                ("single", r["instruction"]),
                ("first", f"Use the {name} fixture, not the {other} one."),
                ("last", f"Ignore the {other} fixture. Use the {name} one."),
            ]
            if bilingual:
                prompts.extend(
                    [
                        ("zh_one", f"选择{zh}夹具。"),
                        ("zh_two", f"放入{zh}的槽位。"),
                        ("zh_contrast", f"不要{avoid}，请选{zh}。"),
                    ]
                )
            out = train
        else:
            prompts = [
                ("single", r["instruction"]),
                ("first", f"Move it to the {name} slot, not the {other} slot."),
                ("last", f"Ignore the {other} slot. Place the part in the {name} socket."),
                ("chinese", "请把工件放进" + "红绿蓝黄"[c.COLORS.index(name)] + "色夹具。"),
            ]
            if bilingual:
                prompts.extend(
                    [
                        ("zh_novel", f"把零件送到{zh}位置。"),
                        ("zh_first", f"我要{zh}那个，不是{avoid}的。"),
                        ("zh_last", f"跳过{avoid}槽，把工件放入{zh}槽。"),
                    ]
                )
            out = test
        for kind, text in prompts:
            out.append(
                {
                    "robot": r["robot"],
                    "scene": r["scene"],
                    "frame": int(r["frame"]),
                    "split": r["split"],
                    "kind": kind,
                    "instruction": text,
                    "target": target,
                }
            )
    return train, test


def main(bilingual):
    stage = "bilingual" if bilingual else "contrast"
    initial = "contrast" if bilingual else "adapter"
    report = "bilingual" if bilingual else "language"
    seed = SEED + int(bilingual)
    torch.manual_seed(seed)
    train, test = pairs(bilingual)
    save(c.OUT / (stage + "_labels.csv"), train)
    rows = train + test
    processor, net = vm.load(adapter=initial, trainable=True)
    params = [p for p in net.parameters() if p.requires_grad]
    assert sum(p.numel() for p in params) == 460800
    feats = vm.encode(processor, net, np.load(c.OUT / "images.npz")["rgb"])
    ids, mask = vm.tokens(processor, [r["instruction"] for r in rows])
    vocab = vm.vocabulary(processor, net)
    frames = torch.tensor([r["frame"] for r in rows], device="cuda")
    y = torch.tensor([r["target"] for r in rows], device="cuda")
    tr, val = [
        torch.tensor([i for i, r in enumerate(train) if r["split"] == split], device="cuda")
        for split in ("train", "val")
    ]
    te = torch.arange(len(train), len(rows), device="cuda")

    def logits(ix):
        return vm.forward(net, feats[frames[ix]], ids[ix], mask[ix]) @ vocab.T

    @torch.no_grad()
    def predict(ix):
        net.eval()
        return torch.cat([logits(batch) for batch in ix.split(BATCH)])

    start = perf_counter()
    opt = torch.optim.AdamW(params, lr=0.00018)
    lr = torch.optim.lr_scheduler.CosineAnnealingLR(opt, EPOCHS * len(tr) // BATCH, eta_min=0.00002)
    history = []
    best = float("inf")
    for epoch in range(1, EPOCHS + 1):
        losses = []
        net.model.text_model.train()
        for ix in tr[torch.randperm(len(tr), device="cuda")].split(BATCH):
            opt.zero_grad(set_to_none=True)
            loss = F.cross_entropy(logits(ix), y[ix])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            lr.step()
            losses.append(loss.detach())
        scores = predict(val)
        dev = F.cross_entropy(scores, y[val]).item()
        if dev < best:
            best = dev
            selected = epoch
            net.model.text_model.save_pretrained(c.OUT / stage, save_embedding_layers=False)
        history.append(
            {
                "epoch": epoch,
                "loss": torch.stack(losses).mean().item(),
                "val_loss": dev,
                "val_accuracy": (scores.argmax(1) == y[val]).float().mean().item(),
                "seconds": perf_counter() - start,
            }
        )
        print(history[-1], flush=True)
    vm.model_card(stage)
    save(c.OUT / (stage + "_training.csv"), history)
    info = {
        "seed": seed,
        "selected": selected,
        "train_pairs": len(tr),
        "val_pairs": len(val),
        "seconds": history[-1]["seconds"],
        "gpu": torch.cuda.get_device_name(),
        "peak_mib": torch.cuda.max_memory_allocated() / 2**20,
    }
    (c.OUT / (stage + "_runtime.json")).write_text(json.dumps(info, indent=2) + "\n")
    results = []
    physical = {(r["robot"], r["scene"], int(r["action"])): int(r["seated"]) for r in read("physics")}
    for adapter in (initial, stage):
        net.model.text_model.load_adapter(c.OUT / adapter, adapter_name=adapter)
        net.model.text_model.set_adapter(adapter)
        actions = predict(te).argmax(1).tolist()
        for r, action in zip(test, actions, strict=True):
            ok = int(action == r["target"])
            results.append(
                dict(
                    **r,
                    model=adapter,
                    action=action,
                    correct=ok,
                    success=ok * physical[r["robot"], r["scene"], action],
                )
            )
    save(c.OUT / (report + ".csv"), results)
    groups = defaultdict(list)
    for r in results:
        groups[r["model"], r["robot"], r["kind"]].append(r)
    stats = []
    for (model, robot, kind), g in groups.items():
        stats.append(
            {
                "model": model,
                "robot": robot,
                "kind": kind,
                "n": len(g),
                "correct": sum(r["correct"] for r in g),
                "success": sum(r["success"] for r in g),
            }
        )
    save(c.OUT / (report + "_scores.csv"), stats)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bilingual", action="store_true")
    main(parser.parse_args().bilingual)
