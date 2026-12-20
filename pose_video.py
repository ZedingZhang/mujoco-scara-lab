"""Replay three marker-free approaches from the same SO-101 snapshot."""

from planar import mj
from planar_video import comparison
from pose_demos import OUT, prepare, read
from pose_eval import evaluate, policies, scenarios

INDEX = 6
NAMES = {"aug": "增强 RGB CNN", "mask": "掩膜 CNN", "contour": "无标记轮廓拟合"}


def replay():
    m, d = prepare("so101")
    frames = {key: [] for key in NAMES}

    def record(method, state):
        frames[method].append((state.qpos.copy(), state.mocap_pos.copy(), state.mocap_quat.copy()))

    with mj.Renderer(m, 480, 640) as v:
        spec = next(scenarios(INDEX))
        rows = evaluate(m, "so101", d, v, INDEX, spec, policies(), record=record, methods=NAMES)
        results = {r["method"]: r for r in rows}
    saved = {
        r["method"]: r
        for r in read("runs")
        if r["robot"] == "so101" and r["domain"] == "clean" and int(r["case"]) == INDEX
    }
    for method, r in results.items():
        if r["outcome"] != saved[method]["outcome"] or any(
            abs(r[k] - float(saved[method][k])) > 0.02 for k in ("xy_mm", "yaw_deg")
        ):
            raise RuntimeError("Replay mismatch")
    comparison(
        m,
        d,
        frames,
        results,
        NAMES,
        OUT,
        "无标记装配   /   SO-101 如何执行从 SCARA 学到的动作？",
        "常规工况 6   ·   上排为即将松爪时的工件，下排为仿真结束状态。三组共用同一抓取快照。",
        "SO-101    /    无标记视觉纠偏    /    常规工况 6",
    )


if __name__ == "__main__":
    replay()
