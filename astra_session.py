"""A turn-based vision/planning interface for the current Codex session.

The model reads the PNGs and the current requests. There is deliberately no
automatic solver, model fallback, or access to the workstation's answer key here.
"""

import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from PIL import Image

import mission as task

DATA = task.data
COLORS = "RGBY"
SYMBOLS = dict(zip(COLORS + "WES", task.ACTIONS, strict=True))
CONDITIONS = (
    ("clear", "flex", 0),
    ("late", "flex", 0),
    ("combined", "flex", 0),
    ("wall", "flex", 0),
    ("wall", "strict", 0),
    ("persistent", "flex", 0),
    ("wall", "flex", 1),
    ("wall", "flex", 2),
)
GUIDE = """读取每单的 RGB 工位图和工单，按回执更新三位记忆，并给出完整剩余计划。每轮只执行首项。
R 红 G 绿 B 蓝 Y 黄。读图时按左上、右上、左下、右下给出四个颜色字母，每色一次。
记忆按原工单顺序。N 待办，D 通过，B 占用，F 首次退回，X 再次退回。
收到 ok 标记完成。busy 暂时占用，执行其他项或等待一轮后解除。reject 重试一次，再失败停机。
计划用颜色字母和 W 等待、E 结束、S 停机。按序执行，灵活模式遇占用先做下一项再回来，
没有下一项就等待。严格模式遇占用先等待。每行用编号、记忆、计划、四个颜色字母，空格分隔。
首轮必须读图。后续可以省略颜色串沿用上次读图结果。多单用逗号分开。"""


def design(seed):
    """Eight situations, each paired with both domains and all held-out orders."""
    rng = np.random.default_rng(seed)
    rows = []
    for scene, policy, shifts in CONDITIONS:
        for split in ("test", "shift"):
            for j, shift in enumerate(rng.permutation(4)):
                i = int(rng.integers(100, 2**30))
                rows.append(
                    {
                        "spec": [split, 5, int(shift), i],
                        "seed": 4 * int(rng.integers(100, 2**24)) + j,
                        "scene": scene,
                        "policy": policy,
                        "shifts": shifts,
                    }
                )
    rng.shuffle(rows)
    return rows


def digest(rgb):
    return hashlib.sha256(rgb.tobytes()).hexdigest()


def prepare(out, seed, count):
    """Keep simulator inputs separate from the packets presented to the planner."""
    if not 1 <= count <= 64:
        raise ValueError("Expected between 1 and 64 work orders")
    directory = out / "rgb"
    directory.mkdir(exist_ok=False, parents=True)
    cases = design(seed)[:count]
    m = DATA.cell.model("scara")
    d = DATA.cell.parked(m, "scara")
    with DATA.p.mj.Renderer(m, 320, 320) as v:
        for i, case in enumerate(cases):
            rgb = DATA.photo(m, d, v, case["spec"])
            case["sha256"] = digest(rgb)
            Image.fromarray(rgb).save(directory / f"{i:02}.png")
    (out / "design.json").write_text(json.dumps({"seed": seed, "cases": cases}, indent=2) + "\n")


def load(source):
    data = json.loads((source / "design.json").read_text())
    cases = data["cases"]
    images = []
    for i, case in enumerate(cases):
        with Image.open(source / f"rgb/{i:02}.png") as photo:
            rgb = np.asarray(photo.convert("RGB"))
        if rgb.shape != (320, 320, 3) or digest(rgb) != case["sha256"]:
            raise ValueError(f"Unexpected image for order {i:02}")
        images.append(rgb)
    return cases, np.stack(images)


def packet(i, turn, case, board):
    step, order, memory, receipt = turn
    return {
        "id": f"{i:02}",
        "step": step,
        "image": f"rgb/{i:02}.png",
        "sha256": case["sha256"],
        "instruction": task.instruction(order, case["policy"]),
        "order": "".join(c[0].upper() for c in order),
        "policy": case["policy"],
        "memory": memory,
        "receipt": list(receipt),
        "board": board,
    }


def parse(requests, text):
    """Validate syntax and bind replies to their cases. Never repair decisions."""
    answers = {}
    for row in text.split(","):
        fields = row.split()
        if len(fields) not in (3, 4):
            raise ValueError("Expected ID MEMORY PLAN [BOARD]")
        key, state, plan, *binding = fields
        if key not in requests or key in answers:
            raise ValueError(f"Unexpected or duplicate order {key}")
        board = binding[0] if binding else requests[key]["board"]
        if not board or sorted(board) != sorted(COLORS):
            raise ValueError(f"{key} needs four colors in camera order")
        if len(state) != 3 or not set(state) <= set(task.MEMORY):
            raise ValueError(f"Invalid state for {key}")
        if not 1 <= len(plan) <= 5 or not set(plan) <= set(SYMBOLS):
            raise ValueError(f"Invalid plan for {key}")
        answers[key] = {"memory": state, "plan": plan, "board": board}
    if answers.keys() != requests.keys():
        raise ValueError(f"Missing replies for {sorted(requests.keys() - answers.keys())}")
    return answers


def decode(answer):
    commands = tuple(SYMBOLS[x] for x in answer["plan"])
    first = answer["plan"][0]
    slot = answer["board"].index(first) if first in COLORS else None
    return answer["memory"], commands, slot, answer.get("ms")


def exchange(packets, out, replay=None, *, timed=False):
    """Commit each exchange before applying its actions. Refuse stale replays."""
    requests = {p["id"]: p for p in packets}
    if timed and len(packets) != 1:
        raise ValueError("Interactive timing requires a single order")
    if replay is not None:
        text = next(replay, None)
        if not text:
            raise ValueError("Incomplete transcript")
        record = json.loads(text)
        if record["requests"] != packets:
            raise ValueError("Replay inputs differ from live images, instructions or receipts")
        answers = parse(requests, record["response"])
        if timed:
            ms = record.get("response_ms")
            if ms is None or not np.isfinite(ms) or ms < 0:
                raise ValueError("Missing or invalid interaction time")
            answers[packets[0]["id"]]["ms"] = ms
        return answers

    start = perf_counter()
    (out / "pending.json").write_text(json.dumps(packets, ensure_ascii=False, indent=2) + "\n")
    for p in packets:
        policy = p["policy"]
        job, event = p["receipt"]
        print(p["id"], p["order"], policy, p["memory"], job or "-", event, p["board"] or "-")
    while True:
        text = input(f"Round {packets[0]['step']}, {len(packets)} orders > ").strip()
        try:
            answers = parse(requests, text)
        except ValueError as error:
            print(error)
            continue
        record = {"requests": packets, "response": text}
        if timed:
            ms = (perf_counter() - start) * 1000
            answers[packets[0]["id"]]["ms"] = record["response_ms"] = ms
        with (out / "transcript.jsonl").open("a") as f:
            print(json.dumps(record, ensure_ascii=False), file=f)
        return answers


def transcript(source: Path):
    return iter((source / "transcript.jsonl").read_text().splitlines())
