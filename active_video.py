"""Re-simulate a four-way comparison from the independent test suite."""

import active as ac
import active_eval as ev
from planar_video import comparison
from plot_active import NAMES

INDEX = 1518
DOMAIN = "clean"
METHODS = ("joint", "dagger", "active", "guard")


def replay():
    m, shot = ac.demos.prepare("so101")
    spec = next(s for s in ev.scenarios(INDEX) if s[0] == DOMAIN)
    mu = ev.configure(m, DOMAIN)
    saved = {
        r["method"]: r
        for r in ac.read("test_runs")
        if r["robot"] == "so101" and int(r["case"]) == INDEX and r["domain"] == DOMAIN
    }
    frames, results = {}, {}

    def capture(d):
        return d.qpos.copy(), d.mocap_pos.copy(), d.mocap_quat.copy()

    with ac.p.mj.Renderer(m, 480, 640) as v:
        common = []
        a = ac.start(m, "so101", shot, v, INDEX, spec, lambda d: common.append(capture(d)))
        for method in METHODS:
            trace = common.copy()
            row, _ = ev.rollout(
                a, v, INDEX, spec, method, mu, lambda d, trace=trace: trace.append(capture(d))
            )
            expected = saved[method]
            if any(
                str(row[k]) != expected[k] for k in ("checks", "moves", "frames", "outcome")
            ) or any(abs(row[k] - float(expected[k])) > 0.02 for k in ("xy_mm", "yaw_deg")):
                raise RuntimeError(f"Unexpected replay for {method}")
            frames[method] = trace
            results[method] = row
    comparison(
        m,
        shot,
        frames,
        results,
        {k: NAMES[k] for k in METHODS},
        ac.OUT,
        "SO-101    /    同样稳定落座，松爪时差了多少？",
        "常规脚本 1518   ·   上排为各策略松爪前的最后一帧，下排为最终状态。双达标要求 XY ≤ 1 mm 且偏航误差 ≤ 1°。",
        "SO-101    /    独立验证 1518    /    低位视觉复查与松爪精度",
    )


if __name__ == "__main__":
    replay()
