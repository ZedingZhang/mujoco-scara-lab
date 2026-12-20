"""Create commands for replay. Controller inputs are RGB, frozen VLM features and issued poses."""

import numpy as np
import torch

from continuous_data import HIGH, LOW, OUT, disturbance, p, read
from continuous_model import crops, jaw_states, load
from study import save

METHODS = ("discrete", "direct", "hard", "spatial", "offset", "feedback")


@torch.no_grad()
def sequence(net, goal, method, delta):
    """Output (dx,dy,dyaw,open probability) at each decision, up to two moves."""
    goal = np.clip(goal, LOW, HIGH)
    cmd = np.zeros(3)
    seq = []
    for step in range(3):
        error = goal - cmd
        prob = (
            net.opening(torch.tensor(error, dtype=torch.float32), torch.tensor(float(step == 0)))
            .sigmoid()
            .item()
        )
        if method in ("discrete", "offset"):
            prob = float(step > 0)
        if prob >= 0.5:
            seq.append((np.zeros(3), prob))
            break
        desired = cmd + error
        if step == 0 and method in ("offset", "feedback"):
            desired += delta
        new_cmd = np.clip(desired, LOW, HIGH)
        seq.append((new_cmd - cmd, prob))
        cmd = new_cmd
    return seq


def flatten(seq):
    fields = {"steps": len(seq)}
    for k in range(3):
        delta, prob = seq[k] if k < len(seq) else (None, None)
        fields.update(p.fields(f"step{k}", delta))
        fields[f"open{k}"] = prob
    return fields


@torch.no_grad()
def predict(net, rgb, h, logits):
    x = crops(torch.as_tensor(rgb))
    hidden = torch.as_tensor(h, dtype=torch.float32)
    scores = torch.as_tensor(logits, dtype=torch.float32)
    direct, spatial, points, routing = net.predict(hidden, scores, x)
    hard = points.gather(1, scores.argmax(-1, keepdim=True).expand(-1, -1, 3))
    return {
        "discrete": net.anchors[scores.argmax(-1)].numpy(),
        "direct": direct.numpy(),
        "hard": hard.numpy(),
        "spatial": spatial.numpy(),
        "offset": spatial.numpy(),
        "feedback": spatial.numpy(),
    }, routing.softmax(-1).numpy()


def main():
    torch.set_num_threads(2)
    net = load()
    rows = read("labels")
    images = np.load(OUT / "images.npz")["rgb"]
    f = np.load(OUT / "features.npz")
    frames = [int(r["frame"]) for r in rows[::4] if r["split"] in ("test", "shift")]
    h = f["hidden"].reshape(-1, 4, 576)[frames]
    logits = f["logits"].reshape(-1, 4, 4)[frames]
    goals, weights = predict(net, images[frames], h, logits)
    commands, routes = [], []
    for j, frame in enumerate(frames):
        for k in range(4):
            row = rows[4 * frame + k]
            noise = disturbance(row["scene"])
            routes.append(
                dict(
                    frame=frame,
                    robot=row["robot"],
                    slot=row["slot"],
                    split=row["split"],
                    hard_choice=int(logits[j, k].argmax()),
                    soft_top=int(weights[j, k].argmax()),
                    **{
                        f"weight_{letter}": float(v)
                        for letter, v in zip("ABCD", weights[j, k], strict=True)
                    },
                )
            )
            for method in METHODS:
                predicted = goals[method][j, k]
                seq = sequence(net, predicted, method, noise)
                commands.append(
                    dict(
                        frame=frame,
                        scene=row["scene"],
                        robot=row["robot"],
                        split=row["split"],
                        slot=row["slot"],
                        method=method,
                        instruction=row["instruction"],
                        **p.fields("pred", predicted),
                        **flatten(seq),
                    )
                )
    save(OUT / "actions.csv", p.vision.clean(commands))
    save(OUT / "routing.csv", routes)
    torch.manual_seed(1415)
    err, high, y = jaw_states(10000, "cpu")
    with torch.inference_mode():
        pred = net.opening(err, high) >= 0
    audit = []
    for group, keep in (
        ("hover", high.bool()),
        ("low_hold", (high == 0) & (y == 0)),
        ("low_release", y == 1),
    ):
        audit.append(
            {
                "group": group,
                "n": int(keep.sum()),
                "opens": int(pred[keep].sum()),
                "correct": int((pred[keep] == y[keep]).sum()),
            }
        )
    print(audit)
    save(OUT / "jaw.csv", audit)


if __name__ == "__main__":
    main()
