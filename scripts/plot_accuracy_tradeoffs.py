"""Render the measured validation trade-off from saved experiment reports."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def main():
    root = Path(__file__).resolve().parents[1]
    colab = json.loads((root / "docs/evaluation/crema_full_per_class.json").read_text())
    followup = json.loads((root / "docs/evaluation/crema_followup_validation.json").read_text())
    original_results = colab["validation"] if "validation" in colab else colab
    x = np.arange(3)
    figure, axes = plt.subplots(1, 2, figsize=(12, 5.5))
    figure.patch.set_facecolor("#fafafa")
    colors = ["#697586", "#277da1", "#c45d34"]
    for index, title in enumerate(["Original", "Colab full", "Follow-up"]):
        rows = []
        for modality in ["voice", "face", "fusion"]:
            if index == 2:
                rows.append(followup["validation"][modality + "_followup"])
            else:
                rows.append(original_results[modality + ("_baseline" if index == 0 else "_candidate")])
        for axis, values in zip(axes, [[r["accuracy_unique"] * 100 for r in rows],
                                       [r["recall_unique"]["sad"] * 100 for r in rows]]):
            bars = axis.bar(x + (index - 1) * 0.25, values, width=0.23,
                            color=colors[index], label=title, zorder=3)
            axis.bar_label(bars, fmt="%.1f", fontsize=9, padding=4)
    for axis, title in zip(axes, ["Overall accuracy (%)", "Sad examples correctly recognized (%)"]):
        axis.set_title(title, fontsize=13, loc="left", pad=14)
        axis.set_xticks(x, ["Voice", "Face", "AV fusion"])
        axis.set_ylim(0, 100)
        axis.grid(axis="y", color="#e3e5e8", zorder=0)
        axis.spines[["top", "right", "left"]].set_visible(False)
        axis.tick_params(axis="both", length=0, pad=8)
    figure.suptitle("Higher overall accuracy still leaves sadness regressions", fontsize=17, x=0.06, ha="left", y=0.98)
    handles, labels = axes[0].get_legend_handles_labels()
    figure.legend(handles, labels, ncol=3, loc="upper left", bbox_to_anchor=(0.055, 0.92), frameon=False)
    figure.text(0.06, 0.035, "Development validation: 1,224 clips; unique-majority references per modality. No candidate has been promoted.", fontsize=9, color="#4b5563")
    figure.subplots_adjust(left=0.06, right=0.98, top=0.78, bottom=0.15, wspace=0.18)
    path = root / "docs/evaluation/accuracy_sadness_tradeoff.png"
    figure.savefig(path, dpi=160, facecolor=figure.get_facecolor())
    plt.close(figure)
    print(path)


if __name__ == "__main__":
    main()
