"""Draws docs/images/final-results.png: Google's bot against my pipeline on the 250 held-out questions.

    uv run --no-project --with matplotlib python docs/images/results_chart.py

The numbers are the final-set results in docs/scorecard.md (Dec 22, 2026). The lines are the same 95% Wilson ranges the
scorecard prints as "likely 71% to 93%".
"""

import math
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

OUT = Path(__file__).with_name("final-results.png")

INK, SECONDARY, GRID = "#191919", "#666666", "#e7e7e7"
BOTS = {"Google's bot": "#257de0", "My pipeline": "#f47230"}  # categorical slots 1 and 2, in that order

# (measure, questions, {bot: count}, verdict)
ROWS = [
    ("Correct answers, graded blind by hand", "40 random questions", {"Google's bot": 34, "My pipeline": 33},
     "No measurable difference\n(mine better on 2, worse on 3 of 40)"),
    ("Every needed article given to the writer", "206 questions", {"Google's bot": 155, "My pipeline": 169},
     "Mine found more, p = 0.03"),
    ("Says so when the articles have no answer", "44 questions", {"Google's bot": 25, "My pipeline": 31},
     "Mine ahead, but it could\nbe chance, p = 0.15"),
]


def wilson(count, total, z=1.96):
    share = count / total
    middle = (share + z * z / (2 * total)) / (1 + z * z / total)
    half = z * math.sqrt(share * (1 - share) / total + z * z / (4 * total * total)) / (1 + z * z / total)
    return middle - half, middle + half


def main():
    plt.rcParams.update({"font.family": "Helvetica Neue", "font.size": 10, "text.color": INK})
    fig = plt.figure(figsize=(8, 4.6), dpi=250, facecolor="white")
    ax = fig.add_axes((0.035, 0.2, 0.62, 0.6))

    fig.text(0.035, 0.935, "Google's bot against my pipeline, on 250 held-out questions", fontsize=14.5,
             fontweight="semibold")
    fig.text(0.035, 0.885, "Share each bot got right. The line is the range it likely falls in (95%).", fontsize=10,
             color=SECONDARY)

    y = 0
    for measure, questions, counts, verdict in ROWS:
        total = int(questions.split()[0])
        ax.text(40, y + 0.42, measure, fontsize=10.5, fontweight="medium", va="bottom")
        for offset, (bot, color) in zip((0.12, -0.18), BOTS.items(), strict=True):
            count = counts[bot]
            low, high = wilson(count, total)
            ax.plot([low * 100, high * 100], [y + offset] * 2, color=color, linewidth=2, solid_capstyle="round",
                    zorder=2)
            ax.scatter([count / total * 100], [y + offset], s=60, color=color, edgecolors="white", linewidths=2,
                       zorder=3)
            ax.text(high * 100 + 1.2, y + offset, f"{count / total:.0%}", fontsize=9.5, va="center", color=INK)
        ax.text(101.5, y + 0.42, questions, fontsize=9, va="bottom", color=SECONDARY, ha="left")
        ax.text(101.5, y - 0.03, verdict, fontsize=9.5, va="center", ha="left", color=INK, linespacing=1.3)
        y -= 1.25

    ax.set_xlim(40, 100)
    ax.set_ylim(y + 0.75, 0.85)
    ax.set_xticks(range(40, 101, 10), [f"{tick}%" for tick in range(40, 101, 10)], color=SECONDARY, fontsize=9)
    ax.tick_params(axis="x", length=0, pad=6)
    ax.set_yticks([])
    ax.grid(axis="x", color=GRID, linewidth=1)
    ax.set_axisbelow(True)
    for spine in ax.spines.values():
        spine.set_visible(False)

    keys = [Line2D([], [], marker="o", linestyle="", markersize=7, markerfacecolor=color, markeredgecolor="white",
                   label=bot) for bot, color in BOTS.items()]
    fig.legend(handles=keys, loc="upper left", bbox_to_anchor=(0.03, 0.865), ncol=2, frameon=False, fontsize=9.5,
               handletextpad=0.3, columnspacing=1.4)

    fig.text(0.035, 0.065, r"Google's bot is cheaper and faster: \$8 per 1,000 answers against \$28, and a typical "
             "answer in 4.6 s against 8.0 s.", fontsize=9.5, color=INK)
    fig.text(0.035, 0.025, "Both answered each question once, on Dec 22, 2026, after every choice was made on a "
             "separate tuning set. Gemini 3.5 Flash wrote both bots' answers.", fontsize=8, color=SECONDARY)

    fig.savefig(OUT, facecolor="white")
    print(OUT)


if __name__ == "__main__":
    main()
