"""Marker-free baseline. Fit known box extents to the color silhouette."""

import numpy as np

from planar import angle, unproject


def support(mask, bottom, size):
    # A small majority filter suppresses isolated pixels. Only the outermost
    # left/right points of each scanline can support an enclosing rectangle.
    count = np.zeros_like(mask, dtype=np.uint8)
    for dy in range(3):
        for dx in range(3):
            count[1:-1, 1:-1] += mask[dy : dy + 478, dx : dx + 638]
    clean = count >= 5
    rows = np.flatnonzero(clean.any(1))
    if len(rows) < 22:
        return None
    strip = clean[rows]
    u = np.r_[strip.argmax(1), 639 - strip[:, ::-1].argmax(1)]
    v = np.tile(rows, 2)
    low = unproject(u, v, bottom)
    high = unproject(u, v, bottom + size[2])

    # For each projected axis, every ray must intersect the estimated slab
    # between the known top and bottom planes. The tight bounds are obtained
    # by maximizing the lesser endpoint and minimizing the greater endpoint.
    def search(deg):
        c, s = np.cos(np.radians(deg)), np.sin(np.radians(deg))
        axes = np.stack([np.stack([c, s], 1), np.stack([-s, c], 1)], 1)
        a, b = axes @ low, axes @ high
        hi = np.minimum(a, b).max(2)
        lo = np.maximum(a, b).min(2)
        cost = np.linalg.norm(hi - lo - size[:2], axis=1)
        k = cost.argmin()
        return deg[k], axes[k].T @ ((lo[k] + hi[k]) / 2), cost[k]

    if size[0] == 30:
        # Jaw occlusion distorts corners. Fit the exposed center of the front
        # bottom edge for yaw, then use the full silhouette for translation.
        columns = np.flatnonzero(clean.any(0))
        u = columns[len(columns) // 4 : -len(columns) // 4]
        if len(u) < 15:
            return None
        v = 479 - clean[::-1, u].argmax(0)
        x, y = unproject(u, v, bottom)
        deg = np.degrees(np.arctan(np.polyfit(x, y, 1)[0]))
        yaw, center, cost = search(np.array([deg]))
    else:
        yaw, _, _ = search(np.arange(-40.0, 41.0))
        yaw, center, cost = search(yaw + np.linspace(-1, 1, 41))
    if cost > 5:
        return None
    return np.r_[center, yaw]


def estimate(rgb, z):
    r, g, b = rgb.astype(np.float32).transpose(2, 0, 1)
    cyan = (r < 0.28 * g) & (g > 49) & (b > g * 1.04)
    cyan[:170] = False
    orange = (r > 115) & (g < 0.59 * r) & (g > 0.17 * r) & (b < 0.40 * g)
    rows, cols = np.nonzero(orange)
    if len(cols) < 800:
        return None
    u, v = int(np.median(cols)), int(np.median(rows))
    cyan[: max(v - 18, 170), max(0, u - 62) : u + 62] = False
    fixture = support(cyan, 0, (64, 80, 18))
    part = support(orange, z - 6.5, (30, 20, 12))
    if fixture is None or part is None:
        return None
    delta = fixture - part
    delta[2] = angle(delta[2])
    return delta
