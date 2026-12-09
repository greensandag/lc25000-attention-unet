"""Draw the two static figures of the manuscript at 400 dpi.

    python scripts/draw_static_figures.py --out figures/

fig1_workflow.png      Figure 1, research workflow
fig3_architecture.png  Figure 3, the implemented network (attention gates, deep supervision, filters)

Both figures depend only on lcseg/config.py, not on experimental results.
"""
import argparse
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from lcseg.config import DEFAULT_CFG  # noqa: E402

INK = "#1f2933"
ENC, DEC, BOT = "#cfe3f5", "#d9efe3", "#f3e3c8"
AG, AUX, OUT = "#f6d4d4", "#e6dcf5", "#fff2b3"


def box(ax, x, y, w, h, text, fc, fs=7.2, bold=False, ec=INK, lw=0.8):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.08",
                                fc=fc, ec=ec, lw=lw))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, color=INK,
            fontweight="bold" if bold else "normal", linespacing=1.15)


def arrow(ax, p, q, style="-|>", color=INK, lw=0.9, ls="-", rad=0.0):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle=style, mutation_scale=8, color=color, lw=lw,
                                 linestyle=ls, connectionstyle=f"arc3,rad={rad}", shrinkA=0, shrinkB=0))


def architecture(path):
    m = DEFAULT_CFG["MODEL"]
    t = DEFAULT_CFG["TRAIN"]
    fig, ax = plt.subplots(figsize=(7.2, 4.4))
    ax.set_xlim(0, 14.4)
    ax.set_ylim(0, 8.8)
    ax.axis("off")
    fs = 5.0
    res = [256, 128, 64, 32]
    ex, ew = 0.15, 3.0          # encoder column
    gx, gw = 3.85, 2.7          # attention gates
    dx, dw = 7.3, 3.3           # decoder column
    ox, ow = 11.35, 3.0         # outputs
    h = 1.05
    ys = [7.0, 5.3, 3.6, 1.9]
    box(ax, ex, 8.25, ew, 0.45, "Input 256×256×3", "#ffffff", fs=fs)
    arrow(ax, (ex + ew / 2, 8.25), (ex + ew / 2, ys[0] + h))
    for i, (f, d, y, r) in enumerate(zip(m["enc_filters"], m["enc_dropout"], ys, res)):
        box(ax, ex, y, ew, h, f"Encoder {i + 1} ({r}×{r})\n2 × [3×3 conv, BN, ReLU]\n"
                              f"{f} filters, dropout {d:.2f}", ENC, fs=fs)
        if i < 3:
            arrow(ax, (ex + ew / 2, y), (ex + ew / 2, ys[i + 1] + h))
            ax.text(ex + ew / 2 + 0.1, (y + ys[i + 1] + h) / 2, "max pool 2×2", fontsize=fs, va="center")
    by = 0.2
    box(ax, 3.9, by, 3.0, h, f"Bottleneck (16×16)\n2 × [3×3 conv, BN, ReLU]\n"
                            f"{m['bottleneck_filters']} filters, dropout {m['bottleneck_dropout']:.2f}", BOT, fs=fs)
    arrow(ax, (ex + ew / 2, ys[3]), (3.9, by + h / 2), rad=0.3)
    ax.text(ex + 0.2, 1.05, "max pool 2×2", fontsize=fs)
    dres = [32, 64, 128, 256]
    dys = ys[::-1]
    for k, (f, d, inter, y, r) in enumerate(zip(m["dec_filters"], m["dec_dropout"], m["ag_inter"], dys, dres), 1):
        box(ax, dx, y, dw, h, f"Decoder {k} ({r}×{r})\n2×2 up-conv, concat gated skip\n"
                              f"2 × [3×3 conv, BN, ReLU]\n{f} filters, dropout {d:.2f}", DEC, fs=fs)
        ey = ys[4 - k]
        box(ax, gx, ey + 0.2, gw, 0.65, f"Attention gate {k}\n{inter} intermediate channels", AG, fs=fs)
        arrow(ax, (ex + ew, ey + h / 2), (gx, ey + 0.52))
        arrow(ax, (gx + gw, ey + 0.52), (dx, y + h / 2))
        # gating signal g: the coarser decoder feature (bottleneck for gate 1)
        tgt = (gx + gw * 0.72, ey + 0.2)
        src = (5.9, by + h) if k == 1 else (dx, dys[k - 2] + h * 0.8)
        arrow(ax, src, tgt, color="#8a3b3b", lw=0.6, ls=":")
        if k < 4:
            arrow(ax, (dx + dw / 2, y + h), (dx + dw / 2, dys[k]))
            ax.text(dx + dw / 2 + 0.1, (y + h + dys[k]) / 2, "2×2 up-conv", fontsize=fs, va="center")
    arrow(ax, (6.9, by + h / 2), (dx + dw / 2, dys[0]), rad=0.3)
    ax.text(7.25, 0.55, "2×2 up-conv", fontsize=fs)
    box(ax, ox, dys[3] + 0.05, ow, 0.95, "Main output 256×256×1\n1×1 conv + sigmoid\n"
                                        f"loss weight {t['ds_weights']['main']:.1f}", OUT, fs=fs)
    arrow(ax, (dx + dw, dys[3] + h / 2), (ox, dys[3] + 0.52))
    for key, k, lab in [("aux4", 1, "1/4"), ("aux8", 0, "1/8")]:
        box(ax, ox, dys[k] + 0.05, ow, 0.95, f"Auxiliary output ({lab} resolution)\n1×1 conv + sigmoid\nbilinear to 256×256\nloss weight {t['ds_weights'][key]:.1f}", AUX, fs=fs)
        arrow(ax, (dx + dw, dys[k] + h / 2), (ox, dys[k] + 0.52), ls="--")
    ax.text(ox + ow / 2, 0.75, "Dashed: deep supervision,\nused in training only.\nInference uses the main output.\n"
            "Dotted: gating signal g, the coarser\nfeature after the 2×2 up-conv.",
            fontsize=fs, ha="center", va="center")
    fig.savefig(path, dpi=400, bbox_inches="tight", pad_inches=0.03)
    plt.close(fig)


def workflow(path):
    fig, ax = plt.subplots(figsize=(7.2, 3.2))
    ax.set_xlim(0, 14.4)
    ax.set_ylim(0, 6.4)
    ax.axis("off")
    cols = [(0.2, "Data and target", "#eef4fb"), (5.0, "Training", "#eef8f1"), (9.8, "Evaluation", "#fdf5e8")]
    for x, title, c in cols:
        ax.add_patch(FancyBboxPatch((x, 0.15), 4.4, 6.0, boxstyle="round,pad=0.02,rounding_size=0.12",
                                    fc=c, ec="#9aa5b1", lw=0.8))
        ax.text(x + 2.2, 5.85, title, ha="center", va="center", fontsize=7.5, fontweight="bold", color=INK)
    bw = 3.9
    left = [("LC25000, 25,000 tiles\n15,000 lung, 10,000 colon, 5 classes", 4.75),
            ("Source grouping by near-duplicate search\n(color-texture candidates, ORB + RANSAC)", 3.65),
            ("Approximately source-disjoint split\ntrain / validation / test, audited", 2.55),
            ("Automatic masks for cancer classes\n(Table 3), empty masks for benign", 1.45),
            ("Consistency check and coverage rule", 0.45)]
    for t, y in left:
        box(ax, 0.45, y, bw, 0.78 if y > 0.5 else 0.6, t, "#ffffff", fs=5.3)
    for (_, y1), (_, y2) in zip(left[:-1], left[1:]):
        arrow(ax, (0.45 + bw / 2, y1), (0.45 + bw / 2, y2 + (0.78 if y2 > 0.5 else 0.6)))
    mid = [("Five configurations: U-Net, Attention\nU-Net, complete model, two loss variants", 4.75),
           ("Combo loss, Adam, early stopping on\nvalidation Dice, fixed seeds", 3.65),
           ("Two-stage baseline: lightweight classifier\n+ mask generator", 2.55),
           ("Threshold fixed at 0.5 before testing", 1.45)]
    for t, y in mid:
        box(ax, 5.25, y, bw, 0.78, t, "#ffffff", fs=5.3)
    for (_, y1), (_, y2) in zip(mid[:-1], mid[1:]):
        arrow(ax, (5.25 + bw / 2, y1), (5.25 + bw / 2, y2 + 0.78))
    right = [("Cancer-only localization\nDice, IoU, precision, recall, per image", 4.75),
             ("Image-level recognition on benign images\nvs mask generator without labels", 3.65),
             ("Ablation and repeated runs\nsource-group clustered statistics", 2.55),
             ("Computational cost\nparameters, GFLOPs, latency, memory", 1.45),
             ("Failure cases and limitations", 0.45)]
    for t, y in right:
        box(ax, 10.05, y, bw, 0.78 if y > 0.5 else 0.6, t, "#ffffff", fs=5.3)
    arrow(ax, (4.6, 3.2), (5.0, 3.2), lw=1.3)
    arrow(ax, (9.4, 3.2), (9.8, 3.2), lw=1.3)
    fig.savefig(path, dpi=400, bbox_inches="tight", pad_inches=0.03)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="figures")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    architecture(os.path.join(a.out, "fig3_architecture.png"))
    workflow(os.path.join(a.out, "fig1_workflow.png"))
    print("written to", a.out)


if __name__ == "__main__":
    main()
