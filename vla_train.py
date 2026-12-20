"""CUDA supervised fine-tuning with a restricted four-action language vocabulary."""

import json
import time

import numpy as np
import torch
from peft import LoraConfig, get_peft_model
from torch.nn import functional as F

import vla_cell as c
import vla_model as vm
from study import save
from vla_physics import read

BATCH = 24
EPOCHS = 12
SEED = 1317


def main():
    torch.manual_seed(SEED)
    processor, net = vm.load()
    rows = read("labels")
    images = np.load(c.OUT / "images.npz")["rgb"]
    frames = torch.tensor([int(r["frame"]) for r in rows], device="cuda")
    y = torch.tensor([int(r["target"]) for r in rows], device="cuda")
    train, val = [
        torch.tensor([i for i, r in enumerate(rows) if r["split"] == k], device="cuda")
        for k in ("train", "val")
    ]
    ids, mask = vm.tokens(processor, [r["instruction"] for r in rows])
    vocab = vm.vocabulary(processor, net)
    feats = vm.encode(processor, net, images)
    print("Cached image tokens", feats.shape, "on", torch.cuda.get_device_name(), flush=True)

    def hidden(ix):
        return vm.forward(net, feats[frames[ix]], ids[ix], mask[ix])

    with torch.no_grad():
        base = torch.cat([hidden(ix) for ix in torch.arange(len(rows), device="cuda").split(BATCH)])
    # Linear probe on the final, multimodal hidden state. Fit normalization on train only.
    mu, sd = base[train].mean(0), base[train].std(0).clamp_min(0.001)
    z = (base - mu) / sd
    head = torch.nn.Linear(z.size(1), 4, device="cuda")
    opt = torch.optim.AdamW(head.parameters(), lr=0.003)
    for _ in range(200):
        loss = F.cross_entropy(head(z[train]), y[train])
        opt.zero_grad()
        loss.backward()
        opt.step()
    np.savez(
        c.OUT / "probe.npz",
        mu=mu.cpu().numpy(),
        sd=sd.cpu().numpy(),
        w=head.weight.detach().cpu().numpy(),
        b=head.bias.detach().cpu().numpy(),
    )
    print(
        "val zero, probe",
        *((out[val].argmax(1) == y[val]).float().mean().item() for out in [base @ vocab.T, head(z)]),
        flush=True,
    )
    config = LoraConfig(
        r=8, lora_alpha=16, target_modules=["q_proj", "v_proj"], lora_dropout=0.05, bias="none"
    )
    net.model.text_model = get_peft_model(net.model.text_model, config)
    params = [p for p in net.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=0.00045)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt, EPOCHS * (len(train) // BATCH), eta_min=0.00003
    )
    history = []
    best = float("inf")
    start = time.perf_counter()
    for epoch in range(1, EPOCHS + 1):
        net.model.text_model.train()
        losses = []
        for ix in train[torch.randperm(len(train), device="cuda")].split(BATCH):
            opt.zero_grad(set_to_none=True)
            logits = hidden(ix) @ vocab.T
            loss = F.cross_entropy(logits, y[ix])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            scheduler.step()
            losses.append(loss.detach())
        net.eval()
        with torch.no_grad():
            pred = torch.cat([hidden(ix) for ix in val.split(BATCH)]) @ vocab.T
            dev = F.cross_entropy(pred, y[val]).item()
            score = (pred.argmax(1) == y[val]).float().mean().item()
        if dev < best:
            best = dev
            selected = epoch
            net.model.text_model.save_pretrained(c.OUT / "adapter", save_embedding_layers=False)
        history.append(
            {
                "epoch": epoch,
                "loss": torch.stack(losses).mean().item(),
                "val_loss": dev,
                "val_accuracy": score,
                "seconds": time.perf_counter() - start,
            }
        )
        print(history[-1], flush=True)
    vm.model_card("adapter")
    save(c.OUT / "training.csv", history)
    info = {
        "model": vm.REPO,
        "revision": vm.REVISION,
        "gpu": torch.cuda.get_device_name(),
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "train_pairs": len(train),
        "val_pairs": len(val),
        "epochs": EPOCHS,
        "batch": BATCH,
        "selected": selected,
        "seed": SEED,
        "trainable": sum(t.numel() for t in params),
        "parameters": sum(t.numel() for t in net.parameters()),
        "seconds": history[-1]["seconds"],
        "peak_mib": round(torch.cuda.max_memory_allocated() / 2**20, 2),
    }
    (c.OUT / "runtime.json").write_text(json.dumps(info, indent=2) + "\n")


if __name__ == "__main__":
    main()
