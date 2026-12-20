"""Re-simulate and verify a common SO-101 episode for all four policies."""

import adapt_data as ad
import adapt_eval as ae
from planar import mj
from planar_video import comparison
from plot_adapt import METHODS

INDEX = 1101
SPECS = tuple(s for s in ad.policies() if s[0] == "zero" or s[1:] == (200, 1101))


def replay():
    m, d = ae.bench.prepare("so101")
    names = {ad.key(*s): METHODS[s[0]][0] for s in SPECS}
    frames = {k: [] for k in names}

    def record(method, state):
        frames[method].append((state.qpos.copy(), state.mocap_pos.copy(), state.mocap_quat.copy()))

    with mj.Renderer(m, 480, 640) as v:
        spec = next(ae.bench.scenarios(INDEX))
        rows = ae.trial(m, "so101", d, v, INDEX, spec, SPECS, record=record)
        results = dict(zip(names, rows, strict=True))
    saved = {
        ad.key(r["method"], r["budget"], r["pool"]): r
        for r in ad.read("runs")
        if r["robot"] == "so101" and r["domain"] == "clean" and int(r["case"]) == INDEX
    }
    for k, r in results.items():
        if r["outcome"] != saved[k]["outcome"] or any(
            abs(r[v] - float(saved[k][v])) > 0.02 for v in ("xy_mm", "yaw_deg")
        ):
            raise RuntimeError(f"Replay mismatch for {k}")
    comparison(
        m,
        d,
        frames,
        results,
        names,
        ad.OUT,
        "同一条 SO-101 脚本，换臂后的四种策略如何纠偏？",
        "常规工况 1101   ·   除零样本外均使用第 1 组的 200 条示范。上排为松爪前，下排为仿真结束时。",
        "SO-101    /    常规工况 1101    /    零样本与 200 条示范迁移",
    )


if __name__ == "__main__":
    replay()
