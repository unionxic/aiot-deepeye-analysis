"""Figures of the report. Style follows the figures of the DeepEye paper (MobiSys 2017, Fig. 13 and 15):
flat bars in #FF3333 / #3333FF / #339933 / #333333 (sampled from the paper's figures), left and bottom
spines only, no grid, value labels above the bars, sub-captions (a), (b) under the panels.
Colour by entity: split = blue, cloud = green, on-device = red, DeepEye and single cell = dark.
Run: python3 figs.py [ko|en] [outdir]   -> fig_*.pdf (vector, 3.3 in wide = one column)"""
import os
import sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
from matplotlib.patches import FancyBboxPatch

FP = "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"
fm.fontManager.addfont(FP)
plt.rcParams.update({"font.family": fm.FontProperties(fname=FP).get_name(), "axes.unicode_minus": False,
                     "font.size": 7, "axes.linewidth": 0.8, "xtick.major.width": 0.8, "ytick.major.width": 0.8,
                     "xtick.major.size": 3, "ytick.major.size": 3, "hatch.linewidth": 0.6})
LANG = sys.argv[1] if len(sys.argv) > 1 else "ko"
OUT = sys.argv[2] if len(sys.argv) > 2 else "."
EN = {
    "분할 추론": "Split", "클라우드\n방식": "Cloud", "온디바이스\n방식": "On-device", "분할 추론\n(제안)": "Split\n(proposed)",
    "클라우드 방식": "Cloud", "온디바이스 방식": "On-device",
    "웨어러블": "Wearable", "기기 밖으로 나가는 것": "Leaves the device", "클라우드": "Cloud",
    "촬영": "capture", "시각 특징 68~494kB": "visual features 68-494 kB",
    "분할\n68kB": "Split\n68 kB", "분할\n494kB": "Split\n494 kB", "클라우드": "Cloud", "온디바이스": "On-device",
    "분할 추론 68kB (처음 가정)": "Split, 68 kB (first assumed)", "분할 추론 494kB": "Split, 494 kB",
    "단일": "Single", "이기종": "Hetero.", "사진 60kB": "photo 60 kB", "없음": "nothing",
    "전송은 Bluetooth LE로 스마트폰을 거친다": "Sent over Bluetooth LE via the smartphone",
    "시간 (초)": "Time (s)", "(a) 촬영 후 기기 동작 시간": "(a) Device time after capture", "에너지 (J)": "Energy (J)",
    "모델\n실행": "model\nrun", "(b) 요청당 기기 에너지": "(b) Device energy per request",
    "(a) 30초 주기\n375mAh": "(a) Every 30 s\n375 mAh", "(b) 하루 4.4회\n375mAh": "(b) 4.4 per day\n375 mAh",
    "(c) 30초 주기\n2400mAh": "(c) Every 30 s\n2400 mAh", "사용 시간 (시간)": "Battery life (h)",
    "(a) 30초 주기": "(a) Every 30 s", "(b) 하루 4.4회": "(b) 4.4 per day", "단일 cell": "Single", "이기종 배터리": "Heterogeneous",
    "W8A8\n(실행 때)": "W8A8\n(dynamic)", "W8A8\n(COCO\n100)": "W8A8\n(COCO\n100)", "W8A8\n(COCO\n500)": "W8A8\n(COCO\n500)",
    "W8A8\n(train\n500)": "W8A8\n(train\n500)", "민감한\nlayer만\nA16": "sensitive\nlayer\nat A16",
    "정답률 변화 (%p)": "Accuracy change (pp)", "(a) 정답률 변화": "(a) Accuracy change",
    "보내는 시각 특징의 크기 (kB)": "Size of the transmitted visual features (kB)",
    "(b) 30초 주기의 사용 시간 (375mAh, 단일 cell)": "(b) Battery life at a 30 s period (375 mAh, single cell)",
}


def T(s):
    return EN[s] if LANG == "en" else s


RED, BLUE, GREEN, DARK, GRAY = "#FF3333", "#3333FF", "#339933", "#333333", "#B5B5B5"
LBLUE = "#A9A9FF"          # split inference at the size first assumed (67.9 kB); solid blue is 494 kB
W = 3.3
SETUPS = [T("분할 추론"), T("클라우드\n방식"), T("온디바이스\n방식")]
SCOL = [BLUE, GREEN, RED]


def clean(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.tick_params(labelsize=6.5)


def labels(ax, xs, ys, fmt="{:g}", dy=0.02, size=6.5):
    top = ax.get_ylim()[1]
    for x, y in zip(xs, ys):
        ax.text(x, y + top * dy, fmt.format(y), ha="center", va="bottom", fontsize=size)


def sub(ax, text, y=-0.42):
    ax.text(0.5, y, text, transform=ax.transAxes, ha="center", va="top", fontsize=7)


def save(fig, name):
    fig.savefig(os.path.join(OUT, name))
    plt.close(fig)
    print("saved", name)


# ---------------------------------------------------------------- Fig. 1: the three setups
def fig_system():
    fig = plt.figure(figsize=(W, 1.95))
    ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, 100); ax.set_ylim(0, 60); ax.axis("off")

    def box(x0, x1, y, color, text, hatch=False, h=9.5):
        if hatch:
            p = FancyBboxPatch((x0, y - h / 2), x1 - x0, h, boxstyle="round,pad=0,rounding_size=1.2",
                               fc="white", ec=color, lw=1.0, hatch="////")
            ax.add_patch(p)
            ax.text((x0 + x1) / 2, y, text, ha="center", va="center", fontsize=6.3 if len(text) < 6 else 5.2,
                    color="#111111", bbox=dict(fc="white", ec="none", pad=0.6))
        else:
            ax.add_patch(FancyBboxPatch((x0, y - h / 2), x1 - x0, h, boxstyle="round,pad=0,rounding_size=1.2",
                                        fc=color, ec=color, lw=1.0))
            ax.text((x0 + x1) / 2, y, text, ha="center", va="center", fontsize=6.3, color="white")

    def arrow(x0, x1, y, text, tx=None):
        ax.annotate("", xy=(x1, y), xytext=(x0, y), arrowprops=dict(arrowstyle="-|>", lw=0.9, color="#333333",
                                                                    shrinkA=0, shrinkB=0, mutation_scale=7))
        ax.text((x0 + x1) / 2 if tx is None else tx, y + 1.6, text, ha="center", va="bottom", fontsize=6.3, color="#111111")

    for x, t in ((37, T("웨어러블")), (66.5, T("기기 밖으로 나가는 것")), (88, T("클라우드"))):
        ax.text(x, 56.5, t, ha="center", va="center", fontsize=6.8, color="#333333")
    ax.plot([16, 99.5], [52.5, 52.5], color="#333333", lw=0.6)
    ys = (43, 27, 11)
    for y, t in zip(ys, (T("분할 추론\n(제안)"), T("클라우드\n방식"), T("온디바이스\n방식"))):
        ax.text(0.8, y, t, ha="left", va="center", fontsize=6.8, color="#111111", linespacing=1.25)
    # split
    box(17, 25, ys[0], BLUE, T("촬영"), hatch=True); box(27, 52, ys[0], BLUE, "encoder 675M")
    arrow(54, 78, ys[0], T("시각 특징 68~494kB")); box(79.5, 99.5, ys[0], BLUE, "LLM 72B")
    # cloud
    box(17, 25, ys[1], GREEN, T("촬영"), hatch=True)
    arrow(27, 78, ys[1], T("사진 60kB"), tx=66.5); box(79.5, 99.5, ys[1], GREEN, "encoder +\nLLM 72B")
    # on-device
    box(17, 25, ys[2], RED, T("촬영"), hatch=True); box(27, 60, ys[2], RED, "encoder + LLM 1.5B")
    ax.text(66.5, ys[2], T("없음"), ha="center", va="center", fontsize=6.3, color="#555555")
    ax.text(58, 2.0, T("전송은 Bluetooth LE로 스마트폰을 거친다"), ha="center", va="center", fontsize=6, color="#333333")
    save(fig, "fig_system.pdf")


# ---------------------------------------------------------------- Fig. 2: one request
def fig_request():
    fig, (a, b) = plt.subplots(1, 2, figsize=(W, 1.46))
    x = [0, 1, 2, 3]
    names = [T("분할\n68kB"), T("분할\n494kB"), T("클라우드") + "\n", "\n" + T("온디바이스")]   # staggered: the two do not fit side by side
    col = [LBLUE, BLUE, GREEN, RED]
    t = [1.8, 4.4, 0.4, 8.4]
    a.bar(x, t, width=0.62, color=col); a.set_ylim(0, 10.0); a.set_ylabel(T("시간 (초)"))
    a.set_xticks(x); a.set_xticklabels(names, fontsize=5.6); clean(a); labels(a, x, t)
    sub(a, T("(a) 촬영 후 기기 동작 시간"), y=-0.33)
    cap, add_ = 7.19, [3.81, 5.29, 0.21, 21.27]
    b.bar(x, [cap] * 4, width=0.62, color=GRAY, label=T("촬영"))
    b.bar(x, add_, width=0.62, bottom=[cap] * 4, color=col)
    b.set_ylim(0, 33.5); b.set_ylabel(T("에너지 (J)")); b.set_xticks(x); b.set_xticklabels(names, fontsize=5.6); clean(b)
    labels(b, x, [cap + v for v in add_], fmt="{:.1f}")
    b.text(0, cap / 2, T("촬영"), ha="center", va="center", fontsize=6, color="#111111")
    b.text(3, cap + add_[3] / 2, T("모델\n실행"), ha="center", va="center", fontsize=6, color="white", linespacing=1.15)
    sub(b, T("(b) 요청당 기기 에너지"), y=-0.33)
    fig.subplots_adjust(left=0.115, right=0.985, top=0.97, bottom=0.31, wspace=0.4)
    save(fig, "fig_request.pdf")


# ---------------------------------------------------------------- Fig. 3: battery life of the three setups
def fig_life():
    from matplotlib.patches import Patch
    fig, axs = plt.subplots(1, 3, figsize=(W, 1.5), gridspec_kw={"width_ratios": [4, 4, 5]})
    col = [LBLUE, BLUE, GREEN, RED]
    data = [([2.73, 2.44, 4.88, 1.11], col, 6.0, T("(a) 30초 주기\n375mAh")),
            ([32.5, 32.5, 36.3, 32.5], col, 44, T("(b) 하루 4.4회\n375mAh")),
            ([22.4, 19.9, 31.9, 9.2, 16.85], col + [DARK], 39, T("(c) 30초 주기\n2400mAh"))]
    for ax, (v, c, top, cap) in zip(axs, data):
        x = list(range(len(v)))
        ax.bar(x, v, width=0.72, color=c); ax.set_ylim(0, top); clean(ax)
        ax.set_xticks([]); ax.set_xlim(-0.6, len(v) - 0.4)
        labels(ax, x, v, size=5.2)
        sub(ax, cap, y=-0.07)
    axs[0].set_ylabel(T("사용 시간 (시간)"))
    fig.legend(handles=[Patch(color=LBLUE, label=T("분할 추론 68kB (처음 가정)")), Patch(color=BLUE, label=T("분할 추론 494kB")),
                        Patch(color=GREEN, label=T("클라우드 방식")), Patch(color=RED, label=T("온디바이스 방식")),
                        Patch(color=DARK, label="DeepEye [1]")],
               loc="upper center", ncol=3, fontsize=5.8, frameon=False, handlelength=1.0, columnspacing=0.9,
               handletextpad=0.4, bbox_to_anchor=(0.53, 1.02), labelspacing=0.25)
    fig.subplots_adjust(left=0.105, right=0.995, top=0.8, bottom=0.19, wspace=0.42)
    save(fig, "fig_life.pdf")


# ---------------------------------------------------------------- Fig. 4: heterogeneous battery
def fig_battery():
    fig, axs = plt.subplots(1, 2, figsize=(W, 1.42))
    for ax, v, top, cap, gain, fmt in ((axs[0], [2.73, 3.72, 2.44, 3.30], 4.7, T("(a) 30초 주기"), ("+36%", "+35%"), "{:.2f}"),
                                       (axs[1], [32.5, 41.5, 32.5, 41.4], 52, T("(b) 하루 4.4회"), ("+28%", "+27%"), "{:.1f}")):
        x = [0, 1, 2.5, 3.5]
        ax.bar(x, v, width=0.72, color=[DARK, LBLUE, DARK, BLUE]); ax.set_ylim(0, top); clean(ax)
        ax.set_xlim(-0.7, 4.2); ax.set_xticks(x)
        ax.set_xticklabels([T("단일"), T("이기종"), T("단일"), T("이기종")], fontsize=5.8)
        labels(ax, x, v, fmt=fmt, size=5.8)
        for xi, vi, g in ((1, v[1], gain[0]), (3.5, v[3], gain[1])):
            ax.text(xi, vi + top * 0.105, g, ha="center", va="bottom", fontsize=6.3, color=BLUE)
        for xc, t in ((0.5, "68kB"), (3.0, "494kB")):
            ax.text(xc, -top * 0.2, t, ha="center", va="top", fontsize=6.3)
        sub(ax, cap, y=-0.36)
    axs[0].set_ylabel(T("사용 시간 (시간)"))
    fig.subplots_adjust(left=0.115, right=0.995, top=0.97, bottom=0.34, wspace=0.3)
    save(fig, "fig_battery.pdf")


# ---------------------------------------------------------------- Fig. 5: encoder quantisation
def fig_encoder():
    fig, ax = plt.subplots(figsize=(W, 1.55))
    names = ["W8", T("W8A8\n(실행 때)"), T("W8A8\n(COCO\n100)"), T("W8A8\n(COCO\n500)"), T("W8A8\n(train\n500)"),
             T("민감한\nlayer만\nA16"), "W8A16"]
    # (change, CI low, CI high) against the uncompressed baseline; None = not measured
    series = [("RealWorldQA", BLUE, [(-0.39, -1.57, 0.78), (-11.90, -15.56, -8.10), (-0.92, -2.48, 0.65), (-0.13, -1.70, 1.44),
                                     None, (-0.78, -2.48, 0.92), (-0.39, -1.57, 0.65)]),
              ("VizWiz", RED, [(-0.10, -0.65, 0.46), None, (-0.19, -1.44, 1.04), (0.21, -0.78, 1.20),
                               (-0.06, -0.86, 0.76), (-0.05, -0.82, 0.71), None]),
              ("TextVQA", GREEN, [(0.15, -0.45, 0.77), None, (-5.04, -6.61, -3.52), (-1.48, -2.63, -0.29),
                                  (0.25, -0.79, 1.27), (0.36, -0.48, 1.20), (0.26, -0.32, 0.83)])]
    w = 0.26
    for k, (name, col, data) in enumerate(series):
        for i, d in enumerate(data):
            if d is None:
                continue
            x = i + (k - 1) * w
            ax.bar(x, d[0], width=w, color=col, label=name if i == 0 else None)
            ax.errorbar(x, d[0], yerr=[[d[0] - d[1]], [d[2] - d[0]]], color="#111111", capsize=1.6, lw=0.7)
            if abs(d[0]) >= 1.0:       # label only changes of 1 pp or more
                ax.text(x, d[1] - 0.5, f"{d[0]:.1f}".replace("-", "\u2212"), ha="center", va="top", fontsize=6)
    ax.axhline(0, color="#333333", lw=0.8)
    ax.set_ylim(-18.5, 2.5); ax.set_ylabel(T("정답률 변화 (%p)"))
    ax.set_xlim(-0.6, 6.6)
    ax.set_xticks(range(7)); ax.set_xticklabels(names, fontsize=5.6, linespacing=1.1); clean(ax)
    ax.spines["bottom"].set_visible(False); ax.tick_params(axis="x", length=0)
    ax.legend(fontsize=6.3, frameon=False, loc="lower right", handlelength=1.2)
    fig.subplots_adjust(left=0.125, right=0.995, top=0.97, bottom=0.26)
    save(fig, "fig_encoder.pdf")


# ---------------------------------------------------------------- Fig. 6: feature size
def fig_size():
    fig, (a, b) = plt.subplots(2, 1, figsize=(W, 2.15), sharex=True, gridspec_kw={"height_ratios": [1.55, 1]})
    rw = [(7.4, -14.51, -18.43, -10.59), (14.8, -6.80, -10.20, -3.40), (29.6, -4.58, -7.32, -1.83),
          (59.1, -2.09, -4.31, 0.13), (118.3, 0.65, -1.18, 2.48), (236.5, 0.00, -1.44, 1.44),
          (473.0, 0.00, -1.18, 1.31), (1182.6, -0.39, -1.44, 0.65)]
    vz = [(29.6, -9.52, -11.35, -7.71), (59.2, -7.65, -9.38, -5.94), (118.4, -4.77, -6.28, -3.30),
          (236.7, -1.60, -2.74, -0.47), (473.4, -0.34, -1.09, 0.43), (1183.6, -0.09, -0.51, 0.32)]
    a.axhline(0, color="#333333", lw=0.8)
    for data, col, mk, ls, name in ((rw, BLUE, "o", "-", "RealWorldQA"), (vz, RED, "s", "--", "VizWiz")):
        x = [d[0] for d in data]; y = [d[1] for d in data]
        a.errorbar(x, y, yerr=[[d[1] - d[2] for d in data], [d[3] - d[1] for d in data]], color=col, marker=mk,
                   ms=3.2, lw=1.2, ls=ls, capsize=2, elinewidth=0.7, label=name)
    a.set_xscale("log"); a.set_ylim(-20, 4); a.set_ylabel(T("정답률 변화 (%p)")); clean(a)
    a.legend(fontsize=6.3, frameon=False, loc="lower right")
    a.text(0.5, -0.09, T("(a) 정답률 변화"), transform=a.transAxes, ha="center", va="top", fontsize=7)
    life = [(29.6, 2.77), (59.1, 2.74), (118.3, 2.70), (236.5, 2.61), (473.0, 2.45), (1182.6, 2.08)]
    x = [d[0] for d in life]; y = [d[1] for d in life]
    b.plot(x, y, color=DARK, marker="D", ms=3, lw=1.2)
    for xi, yi in life:
        b.text(xi, yi + 0.07, f"{yi:.2f}", ha="center", va="bottom", fontsize=5.8)
    b.set_ylim(1.8, 3.15); b.set_ylabel(T("사용 시간 (시간)")); clean(b)
    ticks = [7.4, 14.8, 29.6, 59.1, 118.3, 236.5, 473.0, 1182.6]
    b.set_xticks(ticks); b.set_xticklabels(["7", "15", "30", "59", "118", "237", "473", "1183"], fontsize=6.3)
    b.minorticks_off(); a.minorticks_off()
    b.set_xlabel(T("보내는 시각 특징의 크기 (kB)"), fontsize=7, labelpad=2)
    b.text(0.5, -0.66, T("(b) 30초 주기의 사용 시간 (375mAh, 단일 cell)"), transform=b.transAxes, ha="center", va="top", fontsize=7)
    fig.subplots_adjust(left=0.135, right=0.99, top=0.985, bottom=0.245, hspace=0.3)
    save(fig, "fig_size.pdf")


if __name__ == "__main__":
    fig_system(); fig_request(); fig_life(); fig_battery(); fig_encoder(); fig_size()
