"""Draw the measured latency and CPU trade-off from compare_workers.py output."""
import json
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import Patch


def draw(folder):
    data = json.loads((folder / "workers.json").read_text())["passes"]
    colors = ["#375170", "#047D73"]
    metrics = [("service", "p95_ms", "Processing", 78),
               ("ready", "p95_ms", "Processing + queue", 405),
               ("cpu", "p50_ms", "Process CPU", 92)]
    fig, axes = plt.subplots(1, 3, figsize=(11, 4.65), dpi=144, facecolor="#F6F9FC")
    fig.subplots_adjust(left=.055, right=.965, bottom=.23, top=.68, wspace=.25)
    fig.text(.04, .87, "ReLocate   /   Latency and CPU cost per frame", fontsize=18,
             weight="bold", color="#142F46")
    fig.text(.04, .787, "EuRoC Vicon Room 1    ·    873 stereo pairs per pass    ·    i7-13700H",
             fontsize=11, color="#375170")
    fig.legend(handles=[Patch(color=color, label=label) for color, label in
                        zip(colors, ("Serial", "4 workers"))],
               ncol=2, frameon=False, loc="upper right", bbox_to_anchor=(.975, .93))
    for ax, (key, metric, title, limit) in zip(axes, metrics):
        ax.set_facecolor("none")
        ax.set(xlim=(0, limit), ylim=(-.55, 3.65))
        ax.axis("off")
        ax.set_title(title + "  ·  " + metric[:3], loc="left", fontsize=12, weight="bold", color="#142F46")
        for i, row in enumerate(sorted(data, key=lambda r: (r["repeat"], r["workers"]))):
            value = row[key][metric]
            y = 2.95 - i * .78 - (i // 2) * .38
            ax.barh(y, value, height=.58, color=colors[i % 2])
            ax.text((max(value, 50) if key != "cpu" else value) + limit * .022, y, f"{value:.1f}", va="center", fontsize=11, color="#142F46")
        if key != "cpu":
            ax.axvline(50, color="#AC501B", linestyle="--", linewidth=1.5)
    fig.text(.04, .125, "Top pair     Serial ran first                         Bottom pair     4 workers ran first",
             fontsize=11, color="#142F46")
    fig.text(.04, .058, "All times in milliseconds. Dashed lines mark the 50 ms frame period. CPU time sums work across threads.",
             fontsize=10.5, color="#375170")
    fig.savefig(folder / "workers.png")
    plt.close(fig)


if __name__ == "__main__":
    draw(Path(__file__).resolve().parent / "results/room1")
