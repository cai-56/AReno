"""Draw the allocation and rate comparison from paired runs. No plotting packages."""

import argparse
import html
import math
from pathlib import Path

from metrics import MIB, RAW, rates, read, timing
from run import PATHS
from tables import LABEL, PACKS

DARK = "#132e43"
TEXT = "#355368"
LIGHT = "#d9e4e9"
COLORS = {"base": "#71889a", "revised": "#007567", "701": "#3655b9", "707": "#ad4e22"}


def rect(x, y, w, h, fill, radius=0):
    print(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" fill="{fill}" rx="{radius}"/>')


def text(x, y, value, size=14, color=TEXT, bold=False, anchor="start"):
    style = f'font-size="{size}" fill="{color}" font-weight="{700 if bold else 400}"'
    print(f'<text x="{x}" y="{y}" {style} text-anchor="{anchor}">{html.escape(str(value))}</text>')


def draw(raw):
    data = {(k, p): [timing(raw, k, p, i) for i in range(1, 7)] for k in PACKS for p in PATHS}
    scale = max(40960 / r["wall"] for rows in data.values() for r in rows)
    max_rate = max(100, 100 * math.ceil(scale / 100))
    max_mem = 1024 * math.ceil(max(r["reserved"] for rows in data.values() for r in rows) / 1024)
    print('<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1040 858" width="1040" height="858" role="img">')
    print("<title>Grouping the same four examples for one optimizer update</title>")
    print(
        "<desc>Peaks in MiB, pooled throughput, six individual trials and a separate 6 GiB test. "
        "The linked tables give exact rates and times. Hollow dots flag possible external load.</desc>"
    )
    print('<g font-family="DejaVu Sans, Arial, sans-serif">')
    rect(0, 0, 1040, 858, "#ffffff")
    text(26, 34, "Four 1024-token examples per optimizer update", 25, DARK, True)
    text(27, 61, "Qwen3-0.6B   /   BF16 LoRA   /   RTX 5070 Ti Laptop   /   #701 at 5b1d129   /   #707 at 503e0af", 15)
    rect(24, 82, 992, 1, LIGHT)
    text(27, 110, "Training path", 15, DARK, True)
    text(210, 110, "Allocated / reserved", 15, DARK, True)
    text(595, 110, "Input tokens per second", 15, DARK, True)
    text(957, 110, "6 GiB cap", 15, DARK, True, "middle")
    text(210, 134, f"0 to {max_mem:,} MiB   ·   peak", 13)
    text(595, 134, f"0 to {max_rate:,}   ·   six trials × ten updates", 13)
    text(957, 134, "updates", 13, anchor="middle")
    for j, layout in enumerate(PACKS):
        y = 151 + j * 216
        count = int(layout[1:])
        n = 4 // count
        rect(23, y, 994, 29, "#eff4f7", 3)
        heading = f"{count} row{'s' if count != 1 else ''} per pack, {n} forward/backward pass{'es' if n != 1 else ''}"
        text(33, y + 20, heading, 14, DARK, True)
        for index, path in enumerate(PATHS):
            cy = y + 46 + 29 * index
            color = COLORS[path.removesuffix("off")]
            rows = data[layout, path]
            v = rates(rows)
            text(35, cy + 5, LABEL[path], 15, color, True)
            # Two bars share a zero baseline. Use the same scale for all paths.
            rect(210, cy - 5, 222, 10, "#edf2f5")
            rect(210, cy - 5, round(222 * v["reserved"] / max_mem, 2), 10, "#b5c6d2")
            rect(210, cy - 5, round(222 * v["allocated"] / max_mem, 2), 10, color)
            text(562, cy + 5, f"{v['allocated']:,.0f} / {v['reserved']:,.0f}", 14, TEXT, anchor="end")
            rect(595, cy - 1, 203, 2, "#e2ebef")
            x = 595 + 203 * v["tps"] / max_rate
            points = [(x, 0, 5.4)]
            # Preserve every x-coordinate. Offset close trials vertically so flags stay visible.
            for trial in sorted(rows, key=lambda t: (not t["flagged"], t["repeat"])):
                pos = 595 + 203 * (40960 / trial["wall"]) / max_rate
                flag = trial["flagged"]
                fill, stroke = ("white", "#a2441a") if flag else ("#7b91a3", "#7b91a3")
                direction = -1 if trial["repeat"] % 2 else 1
                levels = [direction * i for i in (4, -4, 9, -9, 0, 10, -10, 3, -3, 6, -6)]
                gaps = {h: min(math.hypot(pos - u, h - w) - r - 2.8 for u, w, r in points) for h in levels}
                dy = next((h for h in levels if gaps[h] >= 1), max(levels, key=gaps.get))
                points.append((pos, dy, 2.8))
                note = f"Round {trial['repeat']}, {40960 / trial['wall']:.2f} tokens/s" + (", flagged" if flag else "")
                print(
                    f'<circle fill="{fill}" stroke="{stroke}" stroke-width="1.2" '
                    f'cx="{pos:.2f}" cy="{cy + dy}" r="2.8"><title>{note}</title></circle>'
                )
            print(f'<circle cx="{x:.2f}" cy="{cy}" r="5.4" fill="{color}" stroke="white" stroke-width="1.4"/>')
            text(867, cy + 5, f"{v['tps']:,.1f}", 14, DARK, True, "end")
            meta, *steps = read(raw, "budget", layout, path, 588)
            assert meta["budget"] == 6144 * MIB
            if steps[-1]["oom"]:
                label, shade = f"OOM at {steps[-1]['step']}", "#9f3a1b"
            else:
                label, shade = f"{len(steps)}/12", "#006650"
            text(957, cy + 5, label, 14, shade, False, "middle")
    rect(24, 801, 992, 1, LIGHT)
    text(
        27,
        823,
        "Color marks peak allocation and pooled speed. Pale bars show reserved peaks. Hollow dots flag possible external load.",
        13,
    )
    text(
        27,
        845,
        "The 6 GiB limit applies only to the training worker in a separate PyTorch allocator test on the 12 GB device.",
        13,
    )
    print("</g></svg>")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, default=RAW)
    draw(parser.parse_args().raw)
