"""Draws the error of each library over its training time, from the output of `quality.py`.

python benchmarks/figure.py benchmarks/results/quality-topk.jsonl benchmarks/results
"""

import json
import math
import sys
from pathlib import Path

ORDER = ["flash-sae", "sparsify", "dictionary_learning", "SAELens"]
THEMES = {
    "light": ("#ffffff", "#191919", "#666666", "#e4e4e4", "#257de0 #f47230 #00b894 #f2a600"),
    "dark": ("#0d1117", "#efefef", "#9c9c9c", "#30363d", "#338ced #e76624 #00a888 #d28e05"),
}
WIDTH, HEIGHT, LEFT, RIGHT, TOP, BOTTOM = 720, 420, 52, 24, 70, 50


def nice(top: float) -> int:
    """A round step that gives four to seven marks."""
    size = 10 ** math.floor(math.log10(top / 4))
    return int(next(m * size for m in (1, 2, 5, 10) if top / (m * size) <= 7))


def draw(rows: list[dict], theme: str) -> str:
    surface, ink, soft, grid, colors = THEMES[theme]
    curves = {n: [(r["seconds"], r["fvu"]) for r in rows if r["library"] == n] for n in ORDER}
    curves = {name: points for name, points in curves.items() if points}
    last = max(points[-1][0] for points in curves.values()) * 1.03
    low, high = 0.2, 0.8

    def at(seconds, fvu):
        x = LEFT + seconds / last * (WIDTH - LEFT - RIGHT)
        y = HEIGHT - BOTTOM - (fvu - low) / (high - low) * (HEIGHT - TOP - BOTTOM)
        return round(x, 1), round(y, 1)

    out = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {WIDTH} {HEIGHT}" '
        f'font-family="system-ui, sans-serif" font-size="15">',
        f'<rect width="{WIDTH}" height="{HEIGHT}" fill="{surface}"/>',
        f'<text x="{LEFT}" y="22" fill="{ink}" font-weight="600">Error (FVU) after each second of training</text>',
    ]
    for i in range(7):
        fvu = low + i * 0.1
        y = at(0, fvu)[1]
        out.append(f'<path d="M{LEFT} {y}H{WIDTH - RIGHT}" stroke="{grid}"/>')
        out.append(
            f'<text x="{LEFT - 8}" y="{y + 5}" fill="{soft}" text-anchor="end">{fvu:.1f}</text>'
        )
    step = nice(last)
    for seconds in range(0, int(last) + 1, step):
        x = at(seconds, low)[0]
        label = f"{seconds} s" if seconds else "0"
        out.append(
            f'<text x="{x}" y="{HEIGHT - 22}" fill="{soft}" text-anchor="middle">{label}</text>'
        )
    legend = LEFT
    for name, color in zip(ORDER, colors.split(), strict=True):
        if name not in curves:
            continue
        points = [at(s, min(f, high)) for s, f in curves[name]]
        while len(points) > 1 and curves[name][1][1] > high:
            points, curves[name] = points[1:], curves[name][1:]
        line = "L".join(f"{x} {y}" for x, y in points)
        out.append(
            f'<path d="M{line}" fill="none" stroke="{color}" stroke-width="2.5" stroke-linejoin="round"/>'
        )
        x, y = points[-1]
        out.append(
            f'<circle cx="{x}" cy="{y}" r="5" fill="{color}" stroke="{surface}" stroke-width="2"/>'
        )
        seconds = curves[name][-1][0]
        # Two libraries end almost together: one label goes above, the other below
        below = name != "dictionary_learning"
        out.append(
            f'<text x="{x}" y="{y + (22 if below else -13)}" fill="{ink}" text-anchor="middle">{seconds:.0f} s</text>'
        )
        out.append(
            f'<path d="M{legend} 46h18" stroke="{color}" stroke-width="4" stroke-linecap="round"/>'
        )
        out.append(f'<text x="{legend + 26}" y="51" fill="{ink}">{name}</text>')
        legend += 52 + 8.3 * len(name)
    return "\n".join([*out, "</svg>", ""])


if __name__ == "__main__":
    source, folder = Path(sys.argv[1]), Path(sys.argv[2])
    rows = [json.loads(line) for line in source.read_text().splitlines()]
    for theme in THEMES:
        (folder / f"error-over-time-{theme}.svg").write_text(draw(rows, theme))
