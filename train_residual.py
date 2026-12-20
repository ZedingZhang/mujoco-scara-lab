"""On-policy clipped PPO, MuJoCo CPU sampling and CUDA actor/critic updates."""
import argparse
import json
import multiprocessing as mp
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from contact import ACTIONS, Contact, DROP, INPUTS, OUT, model, training_start
from study import save

SEED = 601
UPDATES = 80
BATCH = 64
EPOCHS = 6
GAMMA = .98


def init_worker():
    global sim, start
    sim = model(.5)
    start = training_start(sim)


def sample(job):
    weights, episodes, evaluate, seed = job
    trajectories = []
    for index in episodes:
        rng = np.random.default_rng([602 if evaluate else seed, int(index)])
        magnitude = rng.uniform(1.1, 9.)
        offset = magnitude * (-1 if index % 2 else 1)
        start.mocap_pos[0, 0] = DROP-offset/1000
        noise = rng.normal(0, .05, (3, 2))
        result, _, transitions = Contact(sim, start, 0.).run(
            "ppo", weights, None if evaluate else rng, noise)
        trajectories.append((result, transitions))
    return trajectories


def collect(pool, jobs, weights, index, evaluate=False, seed=SEED):
    episodes = np.arange(BATCH) + index*BATCH
    chunks = [(weights, ids, evaluate, seed) for ids in np.array_split(episodes, jobs)]
    return [row for batch in pool.map(sample, chunks) for row in batch]


def metrics(batch):
    error = np.abs([r["release_error_mm"] for r, _ in batch])
    return dict(reward=float(np.mean([sum(t[2] for t in traj) for _, traj in batch])),
                ok=sum(r["outcome"] == "ok" for r, _ in batch),
                within=int(np.sum(error <= 1)), mae_mm=float(error.mean()),
                transitions=sum(len(t) for _, t in batch))


def networks():
    from torch import nn
    def net(outputs):
        return nn.Sequential(nn.Linear(INPUTS, 32), nn.Tanh(), nn.Linear(32, 32),
                             nn.Tanh(), nn.Linear(32, outputs))
    return net(len(ACTIONS)), net(1)


def distribution(actor, x):
    from torch.distributions import Categorical
    mirror = x.clone()
    mirror[:, [0, 3, 4]] *= -1
    logits = (actor(x)+actor(mirror).flip(-1))*.5
    return Categorical(logits=logits)


def update(batch, actor, critic, optimizer):
    import torch
    obs, actions, returns = [], [], []
    for _, trajectory in batch:
        g = 0.
        for state, act, reward in reversed(trajectory):
            g = reward + GAMMA*g
            obs.append(state)
            actions.append(act)
            returns.append(g)
    x = torch.as_tensor(np.stack(obs), device="cuda")
    a = torch.tensor(actions, dtype=torch.long, device="cuda")
    y = torch.tensor(returns, dtype=torch.float32, device="cuda")
    with torch.no_grad():
        old = distribution(actor, x).log_prob(a)
        adv = y-critic(x).squeeze(-1)
        adv = (adv-adv.mean())/adv.std().clamp_min(1e-6)
    for _ in range(EPOCHS):
        dist = distribution(actor, x)
        ratio = (dist.log_prob(a)-old).exp()
        gain = torch.minimum(adv*ratio, adv*ratio.clamp(.8, 1.2))
        mse = (critic(x).squeeze(-1)-y).square().mean()
        entropy = dist.entropy().mean()
        loss = -gain.mean()+.5*mse-.015*entropy
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(actor.parameters(), .7)
        torch.nn.utils.clip_grad_norm_(critic.parameters(), 1.)
        optimizer.step()
    return dict(entropy=float(entropy.detach()), critic_mse=float(mse.detach()))


def train(jobs, seed=SEED):
    import torch
    if not torch.cuda.is_available():
        raise RuntimeError("This experiment requires CUDA")
    output = OUT if seed == SEED else OUT/str(seed)
    output.mkdir(exist_ok=True, parents=True)
    torch.manual_seed(seed)
    torch.set_num_threads(1)
    actor, critic = [net.cuda() for net in networks()]
    optimizer = torch.optim.Adam([*actor.parameters(), *critic.parameters()], lr=.004)
    meta = dict(gpu=torch.cuda.get_device_name(0), torch=str(torch.__version__),
                cuda=torch.version.cuda, actor_params=sum(p.numel() for p in actor.parameters()),
                seed=seed, updates=UPDATES, batch=BATCH, epochs=EPOCHS, gamma=GAMMA)
    print(meta, flush=True)
    t0 = time.perf_counter()
    train_log, dev_log = [], []
    best = None
    with ProcessPoolExecutor(jobs, mp_context=mp.get_context("spawn"), initializer=init_worker) as pool:
        for k in range(UPDATES+1):
            weights = {n:v.detach().cpu().numpy().copy() for n,v in actor.state_dict().items()}
            if k % 10 == 0:
                check = metrics(collect(pool, jobs, weights, 0, True))
                dev_log.append(dict(update=k, **check))
                rank = (check["within"], check["ok"], -check["mae_mm"])
                if best is None or rank > best[0]:
                    best = (rank, k, weights)
                print(k, check, flush=True)
            if k == UPDATES:
                break
            batch = collect(pool, jobs, weights, k, seed=seed)
            train_log.append(dict(update=k+1, **metrics(batch), **update(batch, actor, critic, optimizer)))
    torch.cuda.synchronize()
    meta.update(best_update=best[1], seconds=round(time.perf_counter()-t0, 2),
                peak_allocated_mib=round(torch.cuda.max_memory_allocated()/2**20, 3),
                transitions=sum(r["transitions"] for r in train_log))
    np.savez_compressed(output/"actor.npz", **best[2])
    save(output/"train.csv", train_log)
    save(output/"dev.csv", dev_log)
    (output/"training.json").write_text(json.dumps(meta, indent=2)+"\n")
    print(meta)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jobs", type=int, default=8)
    parser.add_argument("--seed", type=int, choices=(601, 611, 621), default=SEED)
    args = parser.parse_args()
    train(args.jobs, args.seed)
