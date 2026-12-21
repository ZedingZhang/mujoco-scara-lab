"""Teacher-forced supervised LoRA training on structured work orders and receipts."""

import json
import time

import numpy as np
import torch
from peft import LoraConfig, get_peft_model
from torch.nn import functional as F

import mission as task
import vla_model as vm
from mission_model import Planner
from study import save

SEED, BATCH, EPOCHS = 1701, 24, 12


def records():
    for i, order in enumerate(task.ORDERS[:20]):
        for policy in task.POLICIES:
            for memory, receipt, state, plan in task.examples(order, policy):
                yield i, task.prompt(order, policy, memory, receipt), (*state, *plan)


def main():
    torch.manual_seed(SEED)
    task.OUT.mkdir(exist_ok=True)
    processor, net = vm.load()
    config = LoraConfig(r=8, lora_alpha=16, target_modules=["q_proj", "v_proj"], lora_dropout=0.05)
    net.model.text_model = get_peft_model(net.model.text_model, config)
    model = Planner(processor, net)
    images = np.load(task.data.OUT / "images.npz")["rgb"]
    feats = vm.encode(processor, net, images[np.r_[0:320:5, 320:352:2]])
    rows = list(records())
    train = torch.tensor([j for j, r in enumerate(rows) if r[0] < 16], device="cuda")
    val = torch.arange(len(train), len(rows), device="cuda")
    ids, mask = model.inputs([r[1] for r in rows])
    ids, mask = F.pad(ids, (0, 8)), F.pad(mask, (0, 8))
    labels = torch.full_like(ids, -100)
    lengths = mask.sum(1).tolist()
    for j, (_, _, answer) in enumerate(rows):
        start = lengths[j]
        y = torch.tensor([task.TOKENS.index(w) for w in answer], device="cuda")
        labels[j, start - 1 : start - 1 + len(y)] = y
        ids[j, start : start + len(y)] = model.words[y]
        mask[j, start : start + len(y)] = 1
    print("train/val", len(train), len(val), ids.shape, flush=True)
    params = [p for p in net.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=0.00045)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt, EPOCHS * len(train.split(BATCH)), eta_min=0.00003
    )
    start, best, history = time.perf_counter(), float("inf"), []
    for epoch in range(1, EPOCHS + 1):
        net.model.text_model.train()
        losses = []
        for ix in train[torch.randperm(len(train), device="cuda")].split(BATCH):
            opt.zero_grad(set_to_none=True)
            rgb = feats[torch.randint(64, (len(ix),), device="cuda")]
            logits = model.logits(rgb, ids[ix], mask[ix])
            loss = F.cross_entropy(logits.flatten(0, 1), labels[ix].flatten())
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            scheduler.step()
            losses.append(loss.detach())
        net.eval()
        with torch.no_grad():
            pred = torch.cat(
                [model.logits(feats[64 + ix % 16], ids[ix], mask[ix]) for ix in val.split(BATCH)]
            )
            y = labels[val]
            dev = F.cross_entropy(pred.flatten(0, 1), y.flatten()).item()
            exact = ((pred.argmax(-1) == y) | (y == -100)).all(1).float().mean().item()
        if dev < best:
            best, selected = dev, epoch
            net.model.text_model.save_pretrained(task.OUT / "planner", save_embedding_layers=False)
        history.append(
            {
                "epoch": epoch,
                "loss": torch.stack(losses).mean().item(),
                "val_loss": dev,
                "val_exact": exact,
                "seconds": time.perf_counter() - start,
            }
        )
        print(history[-1], flush=True)
    save(task.OUT / "training.csv", history)
    info = {
        "seed": SEED,
        "selected": selected,
        "train": len(train),
        "val": len(val),
        "revision": vm.REVISION,
        "gpu": torch.cuda.get_device_name(),
        "parameters": sum(p.numel() for p in params),
    }
    (task.OUT / "runtime.json").write_text(json.dumps(info, indent=2) + "\n")
    cfg = task.OUT / "planner/adapter_config.json"
    args = json.loads(cfg.read_text())
    args.update(base_model_name_or_path=vm.REPO, revision=vm.REVISION)
    cfg.write_text(json.dumps(args, indent=2) + "\n")


if __name__ == "__main__":
    main()
