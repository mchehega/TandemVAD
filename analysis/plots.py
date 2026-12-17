import json
import os
import sys
from pathlib import Path

import numpy as np
import matplotlib

matplotlib.use("pdf")
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
from matplotlib.patches import Patch
from matplotlib.lines import Line2D

R = Path(sys.argv[1])
L = Path(sys.argv[2])
O = Path(sys.argv[3])
for f in ("simsun.ttc", "times.ttf"):
    f = Path(os.environ.get("WINDIR", "")) / "Fonts" / f
    if f.exists():
        fm.fontManager.addfont(f)
plt.rcParams.update(
    {
        "font.family": ["Times New Roman", "SimSun", "Songti SC", "Noto Serif CJK SC"],
        "mathtext.fontset": "stix",
        "font.size": 9,
        "axes.linewidth": 0.7,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "pdf.fonttype": 42,
        "axes.unicode_minus": False,
        "xtick.major.width": 0.7,
        "ytick.major.width": 0.7,
    }
)
BL, OR, GN, GY, PU = "#4b79b6", "#d88a3a", "#5a9e6f", "#a9b1bc", "#7c5aa8"


def save(f, n):
    f.savefig(O / n, bbox_inches="tight", pad_inches=0.02)
    plt.close(f)


D = json.loads((L / "budget_curve.json").read_text())
S = (
    ("ours", "本文调度", "#4b79b6", "-", 1.8),
    ("base", "无调度", "#d88a3a", "--", 1.5),
    ("uniform", "均匀采样", "#8a929d", ":", 1.5),
)
f, ax = plt.subplots(1, 2, figsize=(6.3, 1.85))
for a, ds, t, n0 in zip(
    ax, ("ped2", "avenue"), ("(a) UCSD Ped2", "(b) CUHK Avenue"), (22, 40)
):
    R = D[ds]
    K = sorted({r["calls"] for r in R})
    a.axvline(n0, color="#c3c8cf", lw=0.8, zorder=0)
    for k, l, c, s, w in S[::-1]:
        a.plot(
            K,
            [np.mean([r[k][0] for r in R if r["calls"] == n]) for n in K],
            color=c,
            ls=s,
            lw=w,
            label=l,
            solid_capstyle="round",
        )
    p = [r for r in R if r["tau"] == 1.0 or (ds == "ped2" and r["tau"] == 0.98)][0]
    for k, l, c, s, w in S:
        a.plot(n0, p[k][0], "o", ms=5, color=c, mec="white", mew=0.8, zorder=5)
    a.set_xlim(0, K[-1] * 1.02)
    a.set_ylim(0, 30)
    a.set_yticks([0, 10, 20, 30])
    a.grid(axis="y", color="#e9ebee", lw=0.6)
    a.set_axisbelow(True)
    a.set_title(t, fontsize=9, loc="left", pad=4)
    a.set_xlabel("VLM 调用次数")
    a.tick_params(labelsize=8)
    a.text(n0 - 0.012 * K[-1], 1, "默认设置", fontsize=7.5, color="#6b727c", ha="right")
ax[0].set_ylabel("帧级召回率 / %")
h, l = ax[1].get_legend_handles_labels()
f.legend(
    h[::-1],
    l[::-1],
    ncol=3,
    frameon=False,
    fontsize=8.5,
    loc="upper center",
    bbox_to_anchor=(0.5, 1.07),
    handlelength=2.4,
)
f.subplots_adjust(wspace=0.18, top=0.84)
save(f, "budget_curve.pdf")
