"""Single instruction through RGB, SmolVLM, continuous heads and live MuJoCo feedback."""

import argparse

import numpy as np

import continuous_actions as ctl
import continuous_data as data
import continuous_sim as sim
from continuous_encoder import online
from continuous_features import embed


def main(frame, text, expected, inject, method):
    row = data.read("labels")[frame * 4]
    spec = list(data.specs())[int(row["scene"])]
    rgb = np.load(data.OUT / "images.npz")["rgb"][frame : frame + 1]
    h, logits = embed(rgb, [text], [0])
    goals, w = ctl.predict(ctl.load(), rgb, h[:, None, :], logits[:, None, :])
    predicted = np.clip(goals[method][0, 0], data.LOW, data.HIGH)
    first = predicted + (ctl.disturbance(row["scene"]) if inject else 0)
    print("Policy", method, "VLM choice", data.cell.LETTERS[logits[0].argmax()])
    if method == "spatial":
        print("Weights A-D", w[0, 0].round(4))
    print("Continuous pose (mm, mm, deg)", predicted.round(3))
    robot = row["robot"]
    m = data.cell.model(robot)
    shot = sim.prepare(m, robot, spec)
    log = []
    actions = online(m, robot, predicted, first, log)
    # Explicit reference slot is scoring-only. Never infer the user's intent from the prediction.
    truth = data.scene(spec)[1][data.cell.LETTERS.index(expected)]
    result = sim.run(m, robot, shot, spec, truth, actions)
    for item in log:
        print(
            "Encoder check",
            item["check"],
            "delta",
            sim.pose(item, "error").round(3),
            "release",
            round(item["open_prob"], 4),
        )
    print(robot, "scored against", expected, data.p.vision.clean([result])[0])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--frame", type=int, choices=range(352, 480), default=416)
    parser.add_argument("--instruction", default="把零件送到绿色位置。")
    parser.add_argument("--expected", choices=data.cell.LETTERS, default="D")
    parser.add_argument("--inject", action="store_true")
    parser.add_argument("--method", choices=["hard", "spatial", "direct"], default="hard")
    args = parser.parse_args()
    main(args.frame, args.instruction, args.expected, args.inject, args.method)
