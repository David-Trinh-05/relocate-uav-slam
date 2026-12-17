"""Show every first-pose decision, including failed cases."""
import json
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle


def main():
    root = Path(__file__).parent / "results/transfer"
    fig, ax = plt.subplots(figsize=(11, 4.6))
    ax.set(xlim=(-3.1, 10.4), ylim=(-.95, 6.65))
    ax.axis("off")
    ink = "#172e42"
    ax.text(-3, 6.1, "Can one flight supply the map for another?", size=17, color=ink, weight="bold")
    ax.text(-3, 5.55, "First pose after a camera outage   /   96 map frames   /   5 s sensor-time window", color="#46637a")
    labels = [("same", "Same flight"), ("transfer", "Easy · prefix"), ("dim", "Prefix · dim"),
              ("blur", "Prefix · blur"), ("spread", "Easy · wider span")]
    for index, name in enumerate(("medium", "difficult")):
        offset = 5.25*index
        ax.text(offset, 4.89, f"V1_0{2+index}   /   {name}", weight="bold", color=ink)
        for row, (condition, label) in enumerate(labels):
            data = json.loads((root / f"{name}-{condition}.json").read_text())
            y = 3.52 - .78*row
            if index == 0:
                ax.text(-3, y+.3, label, va="center", color=ink)
            for i, case in enumerate(data["cases"]):
                x = offset+i
                if row == 0:
                    ax.text(x+.46, 4.4, case["incident_id"].split("-")[2], ha="center", color=ink, size=9)
                result = case["outcome"]
                bg = {"correct": "#d0f0e7", "false": "#ffddd2", "timeout": "#e9eef3"}[result]
                text = "—" if result == "timeout" else f"{100*case['position_error_m']:.1f}"
                ax.add_patch(Rectangle((x, y), .92, .66, color=bg))
                ax.text(x+.46, y+.33, text, va="center", ha="center", color=ink, weight="bold")
    ax.text(-3, -.45, "Position error in cm     •     Green = correct     •     Orange = false     •     Dash = timeout", color=ink)
    fig.tight_layout()
    fig.savefig(root / "transfer.png", dpi=170)


if __name__ == "__main__":
    main()
