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
f, ax = plt.subplots(3, 1, figsize=(6.3, 3.3))
for a, (ds, c, t) in zip(
    ax,
    (
        ("ped2", "Test012", "(a) Ped2 Test012"),
        ("ped2", "Test010", "(b) Ped2 Test010"),
        ("avenue", "Test006", "(c) Avenue Test006"),
    ),
):
    m = json.loads((L / ds / "motion.json").read_text())
    s = np.array(m["videos"][c]["scores"])
    th = m["threshold"]
    D = np.array(m["videos"][c]["independent"])
    fps = m["fps"]
    ev = [
        (e["begin"], e["stop"])
        for e in json.loads((L / "metrics.json").read_text())[ds]["details"]
        if e["clip"] == c
    ]
    vs = [v for v in json.loads((L / ds / "votes.json").read_text()) if v["clip"] == c]
    top = max(s.max() * 1.08, th * 1.6)
    x = np.arange(len(s)) / fps
    for p, q in ev:
        a.axvspan(p / fps, q / fps, color="#f6d5d0", lw=0)
    a.plot(x, s, color=OR, lw=1.1)
    a.axhline(th, color="k", lw=0.7, ls="--")
    h = 0.17 * top
    a.fill_between(x, -1.12 * h, -0.62 * h, where=D, color=OR, lw=0, step="mid")
    last = 0
    for v in vs:
        p, q = v["start"] / fps, v["stop"] / fps
        if not v["called"]:
            if v["reason"] == "defer":
                a.add_patch(
                    plt.Rectangle(
                        (p, -2.3 * h), q - p, h, fc="white", ec="k", lw=0.6, ls=":"
                    )
                )
            continue
        col = "white" if v["skip"] else GN if v["p"] >= 0.5 else GY
        a.add_patch(
            plt.Rectangle(
                (p, -2.3 * h),
                q - p,
                h,
                fc=col,
                ec="k",
                lw=0.6,
                hatch="////" if v["skip"] else None,
            )
        )
        if not v["skip"] and v["p"] >= 0.5:
            k = v["stop"] + int(np.ceil(v["review_ms"] * fps / 1000))
            a.plot([k / fps] * 2, [-2.3 * h, top], color=GN, lw=1.1)
    a.set_xlim(0, len(s) / fps)
    a.set_ylim(-2.5 * h, top)
    a.set_yticks([0, round(th, 2)] if top < 3 else [0, 2])
    a.set_title(t, fontsize=8.5, loc="left", pad=2)
    a.set_ylabel("运动分数", fontsize=8)
    a.tick_params(labelsize=7.5)
ax[-1].set_xlabel("时间 / 秒")
f.legend(
    handles=[
        Patch(fc="#f6d5d0", label="真实异常"),
        Line2D([], [], color=OR, label="运动分数"),
        Line2D([], [], color="k", ls="--", lw=0.7, label="运动阈值"),
        Patch(fc=OR, label="运动报警"),
        Patch(fc=GN, ec="k", lw=0.6, label="VLM 判为异常"),
        Patch(fc=GY, ec="k", lw=0.6, label="VLM 判为正常"),
        Patch(fc="white", ec="k", lw=0.6, hatch="////", label="跳过调用"),
        Patch(fc="white", ec="k", lw=0.6, ls=":", label="弱候选，暂不调用"),
        Line2D([], [], color=GN, label="VLM 回答返回"),
    ],
    ncol=5,
    fontsize=7,
    frameon=False,
    loc="upper center",
    bbox_to_anchor=(0.5, 1.03),
    columnspacing=1,
    handlelength=1.5,
    labelspacing=0.3,
)
f.subplots_adjust(hspace=0.62, top=0.88)
save(f, "fig2_cases.pdf")
