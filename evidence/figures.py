"""Build the two report figures directly from the original rows, using only Python."""

import argparse
import math
from html import escape
from pathlib import Path
from statistics import mean, median

from summarize import MIB, PATHS, SFT_PATHS, measurements, read

NAMES = {"base": "Original", "fixed": "Residual fix", "701": "#701", "707": "#707"}
COLORS = {"base": "#5b6b7e", "fixed": "#227069", "701": "#22609d", "707": "#983b59"}
INK, MUTED, PALE = "#142c42", "#485f74", "#e0e7ed"


class Figure:
    def __init__(self, height, title, description):
        self.rows = [
            f'<svg xmlns="http://www.w3.org/2000/svg" width="1100" height="{height}" viewBox="0 0 1100 {height}" role="img" aria-labelledby="title desc">',
            f'<title id="title">{escape(title)}</title>',
            f'<desc id="desc">{escape(description)}</desc>',
            '<rect width="100%" height="100%" fill="white"/>',
            '<g font-family="Arial, Helvetica, sans-serif">',
        ]
        self.text(38, 43, title, 26, bold=True)
        self.text(38, 73, description, 15, MUTED)

    def text(self, x, y, value, size=15, color=INK, align="start", bold=False):
        self.rows.append(
            f'<text x="{x:.1f}" y="{y:.1f}" fill="{color}" font-size="{size}" text-anchor="{align}" '
            f'font-weight="{700 if bold else 400}">{escape(str(value))}</text>'
        )

    def box(self, x, y, w, h, color, radius=0):
        self.rows.append(
            f'<rect x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}" fill="{color}" rx="{radius}"/>'
        )

    def write(self, file):
        file.write_text("\n".join(self.rows + ["</g>", "</svg>", ""]), encoding="utf-8", newline="\n")


def shifts(raw, out):
    colors = {"": "#d8eeeb", "X": "#356da8", "W": "#a85c13", "XW": "#8d3452"}
    fig = Figure(
        760,
        "When a common logit shift changes the gradient",
        "129 classes, target last, upstream 1. Every loss and selected log probability passed. Letters mark gradients outside tolerance.",
    )
    for x, (code, title) in zip((38, 251, 465, 673), colors_and_titles(colors), strict=True):
        fig.box(x, 97, 32, 24, colors[code], 3)
        fig.text(x + 16, 114, code, 12, "white", "middle", True)
        fig.text(x + 42, 115, title, 15)
    for row, dtype in enumerate(("torch.float32", "torch.bfloat16")):
        y0 = 191 + 266 * row
        tol = 1e-4 if row == 0 else 0.02
        fig.text(38, y0 + 14, "FP32" if row == 0 else "BF16", 19, bold=True)
        fig.text(38, y0 + 39, "L2 limit", 14, MUTED)
        fig.text(38, y0 + 59, "0.01%" if row == 0 else "2%", 16, bold=True)
        fig.text(126, y0 + 12, "Gap", 14, MUTED, "end")
        for j, path in enumerate(PATHS):
            x0 = 143 + j * 236
            cases = {(r["gap"], r["offset"]): r for r in read(raw / f"sweep-{path}.jsonl") if r["dtype"] == dtype}
            assert len(cases) == 42
            failures = sum(not r["passed"] for r in cases.values())
            fig.text(x0, y0 - 19, NAMES[path], 17, bold=True)
            fig.text(x0 + 194, y0 - 19, f"{failures}/42 fail", 14, MUTED, "end")
            for col, offset in enumerate((0, 4, 8, 16, 32, 64)):
                x = x0 + col * 33
                fig.text(x + 15, y0 + 12, offset, 14, MUTED, "middle")
                for i, gap in enumerate(range(4, 17, 2)):
                    y = y0 + 22 + 26 * i
                    r = cases[gap, offset]
                    code = ("X" if r["dx_rel_l2"] > tol else "") + ("W" if r["dw_rel_l2"] > tol else "")
                    assert r["passed"] == (not code)
                    assert max(r["logp_max_abs"], r["loss_max_abs"]) <= (1e-5 if row == 0 else 1e-2)
                    fig.box(x, y, 30, 23, colors[code], 2)
                    if code:
                        fig.text(x + 15, y + 16, code, 12, "white", "middle", True)
                    if j == col == 0:
                        fig.text(125, y + 16, gap, 14, MUTED, "end")
    fig.box(38, 685, 1024, 1, PALE)
    fig.text(38, 713, "Columns give the common offset s. Rows give the gap between the two largest logits.", 15)
    fig.text(
        38,
        738,
        "Reference uses a materialized linear projection and FP32 log_softmax. Counts describe this grid of stress cases only.",
        14,
        MUTED,
    )
    fig.write(out / "shifts.svg")


def colors_and_titles(colors):
    return zip(colors, ("Within tolerance", "Hidden state", "Head weight", "Both gradients"), strict=True)


def timing(raw, out, rounds):
    data = []
    for ctx in (256, 1024, 4096):
        peaks, rates, pooled = {}, {}, {}
        for path in SFT_PATHS:
            trials = [measurements(read(raw / f"sft-{path}-{ctx}-{k}.jsonl")) for k in range(1, rounds + 1)]
            peaks[path] = max(r["result"]["audit_allocated"] for trial in trials for r in trial) / MIB
            pooled[path] = ctx / mean(r["wall_s"] for trial in trials for r in trial)
            rates[path] = [ctx / mean(r["wall_s"] for r in trial) for trial in trials]
        for name, ref in (("fixed", "base"), ("701", "701off"), ("707", "707off")):
            delta = [100 * (x / y - 1) for x, y in zip(rates[name], rates[ref], strict=True)]
            data.append(
                (
                    ctx,
                    name,
                    peaks[ref] - peaks[name],
                    100 * (pooled[name] / pooled[ref] - 1),
                    min(delta),
                    median(delta),
                    max(delta),
                )
            )
    fig = Figure(
        678,
        "Full SFT updates on one RTX 5070 Ti Laptop GPU",
        f"Qwen3-0.6B, BF16, LoRA rank 8. Dots show the median of {rounds} paired gains. Lines show the range. Pooled counts all {rounds * 10} steps per path.",
    )
    max_mb = math.ceil(max(abs(row[2]) for row in data) / 500) * 500 or 500
    extent = max(5, math.ceil(max(abs(v) for row in data for v in row[-3:]) / 5) * 5)
    for x, label in [
        (38, "Tokens"),
        (133, "Comparison"),
        (310, "Peak allocation saved (MiB)"),
        (675, "Input throughput change (%)"),
    ]:
        fig.text(x, 116, label, 16, bold=True)
    fig.text(973, 147, "Median", 14, INK, "end", bold=True)
    fig.text(1054, 147, "Pooled", 14, INK, "end", bold=True)
    for i in range(3):
        top = 158 + i * 144
        if i % 2 == 0:
            fig.box(28, top, 1044, 141, "#f4f7fa", 4)
        fig.text(38, top + 77, data[3 * i][0], 19, bold=True)
    for i in range(3):
        x = 321 + i * 121
        fig.text(x, 147, round(i * max_mb / 2), 13, MUTED, "middle")
        fig.box(x, 158, 1, 429, PALE)
        x = 689 + i * 103
        fig.text(x, 147, f"{(i - 1) * extent:g}", 13, MUTED, "middle")
        fig.box(x, 158, 1.5 if i == 1 else 1, 429, "#8294a7" if i == 1 else PALE)
    for i, (_, path, mb, pool, lo, mid, hi) in enumerate(data):
        color = COLORS[path]
        y = 181 + 48 * i
        label = "Fix vs original" if path == "fixed" else f"#{path} on vs off"
        fig.text(133, y + 5, label, 15, color, bold=True)
        length = mb * 242 / max_mb
        if length >= 1:
            fig.box(321, y - 7, length, 14, color, 2)
        precision = 3 if abs(mb) < 0.01 else 2 if abs(mb) < 0.1 else 1
        fig.text(651, y + 5, f"{mb:,.{precision}f}", 15, INK, "end")
        scale = 103 / extent
        a, b, c = [792 + scale * v for v in (lo, mid, hi)]
        fig.box(a, y - 1.4, max(0.1, c - a), 2.8, color)
        for x in (a, c):
            fig.box(x - 1, y - 6, 2, 12, color)
        fig.box(b - 6, y - 6, 12, 12, color, 6)
        fig.text(973, y + 5, f"{mid:+.1f}%", 16, INK, "end", bold=True)
        fig.text(1054, y + 5, f"{pool:+.1f}%", 16, INK, "end")
    fig.text(
        38,
        624,
        "Each candidate uses its own disabled control. This removes the separate storage effect of tying head and embedding weights.",
        15,
    )
    fig.text(
        38,
        650,
        "Two warmups and ten measured public Trainer calls per trial. Positive values indicate savings or higher throughput.",
        14,
        MUTED,
    )
    fig.write(out / "training.svg")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("directory", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--rounds", type=int, default=6)
    parser.add_argument("--shifts-only", action="store_true")
    args = parser.parse_args()
    args.output.mkdir(exist_ok=True, parents=True)
    shifts(args.directory, args.output)
    if not args.shifts_only:
        timing(args.directory, args.output, args.rounds)
