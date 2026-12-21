"""Three-job work orders. The reference scheduler is for supervision and scoring only."""

from itertools import permutations

import continuous_data as data

OUT = data.p.ROOT / "week17"
COLORS = data.cell.COLORS
MEMORY = ("N", "D", "B", "F", "X")
ACTIONS = (*COLORS, "wait", "end", "stop")
TOKENS = MEMORY + ACTIONS
INITIAL = "NNN"
START = ("", "start")
POLICIES = ("strict", "flex")
FAULTS = ("clean", "busy", "reject", "persistent")
# Each split is balanced over colors in each job position.
ORDERS = [
    tuple(COLORS[(i + shift) % 4] for i in (0, a, b))
    for a, b in permutations((1, 2, 3), 2)
    for shift in range(4)
]


def instruction(order, policy):
    colors = "、".join("红绿蓝黄"[COLORS.index(c)] for c in order)
    rule = "遇占用先等待" if policy == "strict" else "遇占用先做下一项再回来"
    return f"依次放入{colors}槽。{rule}。质检失败重试一次，再失败就停止。"


def prompt(order, policy, memory, receipt):
    # Route a receipt to its job, without computing completion or choosing an action.
    color, event = receipt
    rows = [
        f"{job} {state} {event if job == color else '-'}"
        for job, state in zip(order, memory, strict=True)
    ]
    return (
        instruction(order, policy)
        + "\n"
        + "\n".join(rows)
        + (f"\n{event if not color else 'update'}\nMemory and plan:")
    )


def teacher(order, policy, memory, receipt):
    color, event = receipt
    new = list(memory.replace("B", "N"))
    if color:
        j = order.index(color)
        new[j] = {"ok": "D", "busy": "B", "reject": "X" if memory[j] == "F" else "F"}[event]
    state = "".join(new)
    if "X" in state:
        return state, ("stop",)
    todo = [c for c, s in zip(order, state, strict=True) if s != "D"]
    if "B" in state:
        if policy == "flex" and len(todo) > 1:
            todo[0], todo[1] = todo[1], todo[0]
        else:
            todo.insert(0, "wait")
    return state, (*todo, "end")


def examples(order, policy):
    """Unique teacher transitions for all single faults, including an occupied last job."""
    seen = set()
    for fault in FAULTS:
        for affected in order:
            memory, receipt, count = INITIAL, START, 0
            for _ in range(8):
                state, plan = teacher(order, policy, memory, receipt)
                if (memory, receipt) not in seen:
                    yield memory, receipt, state, plan
                    seen.add((memory, receipt))
                memory, action = state, plan[0]
                if action in ("end", "stop"):
                    break
                if action == "wait":
                    receipt = ("", "wait")
                elif action == affected and (count == 0 or fault == "persistent"):
                    count += 1
                    receipt = (action, {"clean": "ok", "busy": "busy"}.get(fault, "reject"))
                else:
                    receipt = (action, "ok")


def cases():
    # Two frames per test layout and domain. Balance colors and vary the failed job.
    for j in range(16):
        frame = 352 + 8 * (j // 2) + (j % 2) * 4 + (j // 4)
        order = ORDERS[20 + (j + j // 4) % 4]
        yield frame, order, j % 3
