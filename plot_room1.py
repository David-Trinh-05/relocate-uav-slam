"""Render the five paired query windows per EuRoC flight from saved results."""
import json
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch


def draw(folder):
    colors = {"on time": ("#D6F3EC", "#00604F"), "late": ("#FDEBCF", "#884B00"),
              "timeout": ("#E7ECF2", "#334A63"), "false": ("#FFDFDD", "#922000")}
    fig = plt.figure(figsize=(11, 5.3), facecolor="#F8FBFD", dpi=160)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set(xlim=(0, 11), ylim=(0, 5.3))
    ax.axis("off")
    ink = "#122E44"
    ax.text(.32, 4.82, "ReLocate   /   EuRoC Vicon Room 1", fontsize=19, weight="bold", color=ink)
    ax.text(.32, 4.44, "First pose in each 5 s sensor window   ·   Primary replay under load",
            fontsize=12, color="#3F5669")
    ax.text(.32, 3.92, "Query start", fontsize=11, weight="bold", color=ink)
    for i, level in enumerate(("easy", "medium", "difficult")):
        report = json.loads((folder / f"{level}-primary.json").read_text())
        y = 2.91 - i * .97
        ax.text(.32, y + .37, report["benchmark"].split()[-1], fontsize=11, weight="bold", color=ink)
        for j, case in enumerate(report["cases"]):
            x = 2.36 + j * 1.68
            if i == 0:
                start = case["incident_id"].split("-")[2]
                ax.text(x + .78, 3.92, f"Frame {start}", fontsize=11, ha="center", color=ink)
            state = case["outcome"]
            if state == "correct":
                state = "on time" if case["wall_until_decision_ms"] <= 5000 else "late"
            bg, fg = colors[state]
            ax.add_patch(FancyBboxPatch((x, y), 1.56, .83, boxstyle="round,pad=0.01,rounding_size=0.07",
                                        linewidth=0, facecolor=bg))
            text = {"on time": "Correct", "late": "Correct, late", "timeout": "Timeout", "false": "False pose"}
            ax.text(x + .78, y + .52, text[state], fontsize=11.3, weight="bold", ha="center", color=fg)
            label = ("No pose" if state == "timeout" else
                     f"{case['recovery_ms']/1000:.2f} / {case['wall_until_decision_ms']/1000:.2f} s")
            ax.text(x + .78, y + .20, label, fontsize=10.5, ha="center", color=fg)
    ax.text(.32, .54, "Times show sensor time / wall time from the first visible stereo pair.",
            fontsize=11.4, color=ink)
    ax.text(.32, .23, "Late means the pose became available after 5 s of wall time. Each flight uses its own fixed map.",
            fontsize=10.6, color="#3F5669")
    fig.savefig(folder / "windows.png")
    plt.close(fig)


if __name__ == "__main__":
    draw(Path(__file__).resolve().parent / "results/room1")
