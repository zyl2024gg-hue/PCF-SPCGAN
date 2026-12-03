"""Generate Merged Publication-Grade Figure 1 (Architecture + Training + Inference + Seen-Only Proxy Protocol).

Addresses Reviewer 2 Minor #3:
  - Eliminates duplication between old Fig. 1 and old Fig. 2 by merging them into a single cohesive diagram.
  - Uses crisp vector matplotlib graphics with large, legible fonts and clean spacing (zero overlaps).
  - Exports to .eps, .tif (600 DPI), .jpeg (300 DPI), and .png (preview) per Geocarto International guidelines.
"""

from pathlib import Path
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

OUT = Path(r"D:\zero-shot2\paper\figures_rev")
OUT.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "mathtext.fontset": "dejavusans",
    "axes.edgecolor": "none",
})


def box(
    ax, x, y, w, h, title, body="",
    fc="#f8fafc", ec="#334155", title_color="#0f172a", body_color="#334155",
    title_fs=10.2, body_fs=8.5, lw=1.5, title_y=0.74, body_y=0.33,
):
    patch = FancyBboxPatch(
        (x, y), w, h,
        boxstyle="round,pad=0.003,rounding_size=0.012",
        facecolor=fc, edgecolor=ec, linewidth=lw, zorder=3,
    )
    ax.add_patch(patch)
    cx = x + w / 2.0
    if body:
        ax.text(cx, y + h * title_y, title, ha="center", va="center", fontsize=title_fs, fontweight="bold", color=title_color, zorder=4)
        ax.text(cx, y + h * body_y, body, ha="center", va="center", fontsize=body_fs, color=body_color, linespacing=1.25, zorder=4)
    else:
        ax.text(cx, y + h * 0.50, title, ha="center", va="center", fontsize=title_fs, fontweight="bold", color=title_color, zorder=4)


def panel(ax, x, y, w, h, badge, title, fc, ec, badge_fc):
    bg = FancyBboxPatch(
        (x, y), w, h,
        boxstyle="round,pad=0.005,rounding_size=0.016",
        facecolor=fc, edgecolor=ec, linewidth=1.7, zorder=1,
    )
    ax.add_patch(bg)
    bw = 0.032
    bh = 0.038
    bpatch = FancyBboxPatch(
        (x + 0.010, y + h - bh - 0.010), bw, bh,
        boxstyle="round,pad=0.003,rounding_size=0.007",
        facecolor=badge_fc, edgecolor="none", zorder=2,
    )
    ax.add_patch(bpatch)
    ax.text(x + 0.010 + bw / 2.0, y + h - bh / 2.0 - 0.010, badge, ha="center", va="center",
            fontsize=10.5, fontweight="bold", color="white", zorder=3)
    ax.text(x + 0.010 + bw + 0.013, y + h - bh / 2.0 - 0.010, title, ha="left", va="center",
            fontsize=11.0, fontweight="bold", color="#0f172a", zorder=3)


def arrow(ax, p1, p2, color="#334155", lw=1.7, ls="-", rad=0.0):
    arr = FancyArrowPatch(
        p1, p2,
        arrowstyle="-|>,head_length=6.0,head_width=3.5",
        color=color, linewidth=lw, linestyle=ls,
        connectionstyle=f"arc3,rad={rad}", zorder=5,
    )
    ax.add_patch(arr)


def make_fig1():
    fig, ax = plt.subplots(figsize=(14.0, 8.6))
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)
    ax.axis("off")

    ax.text(
        0.5, 0.978,
        "PCF-SPCGAN: Frozen-VLM Feature Synthesis, Dual-Branch Calibration & Seen-Only Proxy Protocol",
        ha="center", va="center", fontsize=13.5, fontweight="bold", color="#0f172a",
    )

    # =========================================================================
    # PANEL A (Top): Frozen Feature & Semantic Prototype Construction
    # =========================================================================
    panel(ax, 0.012, 0.770, 0.976, 0.178, "A", "Frozen Vision-Language Feature & Semantic Prototype Construction (d = 512)", "#f0f9ff", "#0284c7", "#0369a1")

    box(ax, 0.026, 0.788, 0.138, 0.095, "Seen Images", "Seen classes $\\mathcal{Y}^s$ only\n(zero unseen images)", fc="#e0f2fe", ec="#0284c7")
    box(ax, 0.194, 0.788, 0.155, 0.095, "Visual Encoder", "Frozen CLIP-ViT-B/16\nor RemoteCLIP-B/32", fc="#dbeafe", ec="#1d4ed8")
    box(ax, 0.378, 0.788, 0.118, 0.095, "Real Features", "$\\mathbf{x}_i^s \\in \\mathbb{R}^{512}$\n$\\ell_2$-normalized", fc="#eff6ff", ec="#2563eb")

    box(ax, 0.530, 0.788, 0.152, 0.095, "Class Descriptions", "5 texts/class ($\\mathcal{Y}^s \\cup \\mathcal{Y}^u$)\n(unseen: text only)", fc="#dcfce7", ec="#16a34a")
    box(ax, 0.712, 0.788, 0.130, 0.095, "Text Encoder", "Frozen text branch\nmean-pool + $\\ell_2$", fc="#ecfccb", ec="#65a30d")
    box(ax, 0.872, 0.788, 0.100, 0.095, "Prototypes", "$\\mathbf{a}_y \\in \\mathbb{R}^{512}$\n$\\ell_2$-normalized", fc="#f7fee7", ec="#4d7c0f")

    arrow(ax, (0.168, 0.835), (0.190, 0.835), color="#0369a1")
    arrow(ax, (0.353, 0.835), (0.374, 0.835), color="#1d4ed8")
    arrow(ax, (0.686, 0.835), (0.708, 0.835), color="#15803d")
    arrow(ax, (0.846, 0.835), (0.868, 0.835), color="#4d7c0f")

    # =========================================================================
    # PANEL B (Middle Left): SPCGAN Semantic-Conditioned Feature Synthesis
    # =========================================================================
    panel(ax, 0.012, 0.250, 0.458, 0.495, "B", "SPCGAN Training & Feature Synthesis", "#fefce8", "#ca8a04", "#a16207")

    box(ax, 0.026, 0.578, 0.115, 0.100, "Inputs", "Noise $\\mathbf{z} \\sim \\mathcal{N}(0,I_{15})$\nPrototype $\\mathbf{a}_y$", fc="#eff6ff", ec="#2563eb", body_fs=8.3)
    box(ax, 0.168, 0.578, 0.158, 0.100, "Generator G", "MLP: 527$\\to$1024$\\to$1024$\\to$512\n$\\hat{\\mathbf{x}} = G(\\mathbf{z},\\mathbf{a}_y)$ ($\\ell_2$-norm)", fc="#fef9c3", ec="#ca8a04", body_fs=8.0)
    box(ax, 0.353, 0.578, 0.102, 0.100, "Pseudo Feat.", "$\\hat{\\mathbf{x}} \\in \\mathbb{R}^{512}$\n50/seen,\n1000/unseen", fc="#fef08a", ec="#a16207", title_y=0.79, body_y=0.35, body_fs=8.0)

    box(ax, 0.026, 0.422, 0.152, 0.098, "Real Seen Feat.", "Mini-batch $(\\mathbf{x}_i^s, y_i^s)$\n$B=128$ (seen only)", fc="#e0f2fe", ec="#0284c7", body_fs=8.2)
    box(ax, 0.212, 0.422, 0.243, 0.098, "Conditional Critic D", "MLP: 1024$\\to$1024$\\to$1024$\\to$1\nWGAN-GP ($\\lambda_{\\mathrm{gp}}=10$, 5 steps)", fc="#fee2e2", ec="#dc2626", body_fs=8.2)

    box(
        ax, 0.026, 0.268, 0.429, 0.102,
        "Generator Objective",
        "$\\mathcal{L}_G = \\mathcal{L}_{\\mathrm{adv}} + \\lambda_{\\mathrm{sp}}\\,\\mathcal{L}_{\\mathrm{sp}} + \\lambda_{\\mathrm{con}}\\,\\mathcal{L}_{\\mathrm{con}}$\n"
        "($\\mathcal{L}_{\\mathrm{sp}}$: similarity structure alignment;  $\\mathcal{L}_{\\mathrm{con}}$: InfoNCE, $\\tau_{\\mathrm{con}}=0.1$)",
        fc="#eef2ff", ec="#4f46e5", title_color="#312e81", title_y=0.76, body_y=0.33, body_fs=8.3,
    )

    arrow(ax, (0.145, 0.628), (0.164, 0.628), color="#1d4ed8")
    arrow(ax, (0.330, 0.628), (0.349, 0.628), color="#a16207")
    arrow(ax, (0.404, 0.573), (0.404, 0.525), color="#dc2626")
    arrow(ax, (0.182, 0.471), (0.208, 0.471), color="#0284c7")
    arrow(ax, (0.334, 0.417), (0.334, 0.375), color="#4f46e5", ls="--")
    arrow(ax, (0.102, 0.417), (0.102, 0.375), color="#4f46e5", ls="--")

    # =========================================================================
    # PANEL C (Middle Right): Inference-Time Dual-Branch Calibrated Fusion
    # =========================================================================
    panel(ax, 0.488, 0.250, 0.500, 0.495, "C", "Inference-Time Calibrated Stacking & Prototype Fusion", "#fff7ed", "#ea580c", "#c2410c")

    box(ax, 0.502, 0.472, 0.092, 0.118, "Test Image", "Frozen\nencoder\n$\\mathbf{x} \\in \\mathbb{R}^{512}$", fc="#e0f2fe", ec="#0284c7", title_y=0.80, body_y=0.36, body_fs=8.2)

    # Top branch: Classifier C
    box(ax, 0.620, 0.568, 0.118, 0.110, "Classifier C", "Linear head on\nreal seen + pseudo\nlogits $c_y(\\mathbf{x})$", fc="#f3e8ff", ec="#7e22ce", title_y=0.80, body_y=0.35, body_fs=8.0)
    box(ax, 0.764, 0.568, 0.100, 0.110, "Calibrate C", "seen: $c_y - \\gamma$\nunseen: $c_y$\nsoftmax $\\to p^{\\mathrm{cls}}$", fc="#ffedd5", ec="#ea580c", title_y=0.80, body_y=0.35, body_fs=8.0)

    # Bottom branch: Prototype R
    box(ax, 0.620, 0.382, 0.118, 0.110, "Prototype R", "Scaled cosine\n$r_y(\\mathbf{x}) = \\frac{\\cos(\\mathbf{x},\\mathbf{a}_y)}{T}$\n($T = 0.07$)", fc="#ede9fe", ec="#6d28d9", title_y=0.81, body_y=0.34, body_fs=7.9)
    box(ax, 0.764, 0.382, 0.100, 0.110, "Calibrate R", "seen: $r_y - \\gamma$\nunseen: $r_y$\nsoftmax $\\to p^{\\mathrm{proto}}$", fc="#ffedd5", ec="#ea580c", title_y=0.80, body_y=0.35, body_fs=8.0)

    # Fusion box
    box(ax, 0.892, 0.452, 0.082, 0.158, "Fusion", "$(1-\\eta)p^{\\mathrm{cls}}$\n$+\\,\\eta\\,p^{\\mathrm{proto}}$\n$\\Downarrow$\n$\\arg\\max_y p_y$", fc="#ffe4e6", ec="#be123c", title_color="#881337", title_y=0.84, body_y=0.38, body_fs=8.1)

    # Bottom note inside Panel C
    box(ax, 0.502, 0.268, 0.472, 0.072, "Dual-Branch Calibration Design", "Both classifier and prototype seen logits are shifted by $\\gamma$ before softmax; separate $(\\gamma_{\\mathrm{cls}}, \\gamma_{\\mathrm{proto}})$ is also ablated.", fc="#ffffff", ec="#f97316", title_fs=9.3, body_fs=8.1, title_y=0.72, body_y=0.28)

    # Arrows in Panel C
    arrow(ax, (0.598, 0.558), (0.616, 0.616), color="#7e22ce")
    arrow(ax, (0.598, 0.502), (0.616, 0.440), color="#6d28d9")
    arrow(ax, (0.742, 0.623), (0.760, 0.623), color="#ea580c")
    arrow(ax, (0.742, 0.437), (0.760, 0.437), color="#ea580c")
    arrow(ax, (0.868, 0.610), (0.888, 0.555), color="#be123c")
    arrow(ax, (0.868, 0.448), (0.888, 0.505), color="#be123c")

    # Connecting arrow from Panel B Pseudo Feat to Panel C Classifier C
    arrow(ax, (0.459, 0.630), (0.616, 0.638), color="#a16207", lw=1.8, ls="--")

    # =========================================================================
    # PANEL D (Bottom): Unseen-Label-Free Proxy Selection & Target Evaluation
    # =========================================================================
    panel(ax, 0.012, 0.018, 0.976, 0.208, "D", "Unseen-Label-Free Seen-Only Proxy Selection & Fixed Target Evaluation", "#fef2f2", "#dc2626", "#b91c1c")

    box(ax, 0.026, 0.036, 0.214, 0.122, "1. Seen-Only Partitioning", "Hold out 20% of seen classes $\\mathcal{Y}^s$\nas proxy-unseen & 20% of proxy-seen\nimages for disjoint validation (3 splits).", fc="#ffffff", ec="#b91c1c", title_y=0.78, body_y=0.34, body_fs=8.2)
    box(ax, 0.268, 0.036, 0.190, 0.122, "2. Select $\\lambda_{\\mathrm{con}}$", "Train on proxy-seen only;\nselect $\\lambda_{\\mathrm{con}} \\in \\{0, 0.1, 1.0\\}$\nby mean proxy $H$.", fc="#ffffff", ec="#b91c1c", title_y=0.78, body_y=0.34, body_fs=8.2)
    box(ax, 0.486, 0.036, 0.214, 0.122, "3. Select $(\\gamma, \\eta)$", "Unified grid search on seen-only\nproxy splits (same grid for AID &\nNWPU-RESISC45; baselines matched).", fc="#ffffff", ec="#b91c1c", title_y=0.78, body_y=0.34, body_fs=8.2)
    box(ax, 0.728, 0.036, 0.246, 0.122, "4. Fixed Target Evaluation & Audit", "Fix $(\\lambda_{\\mathrm{con}}, \\gamma, \\eta)$ before testing.\nAudit: 0 unseen train labels, 0 image overlap.\nReport $S, U, H$, AUSUC & ZSL $U$ across splits.", fc="#fff1f2", ec="#991b1b", title_y=0.78, body_y=0.34, body_fs=8.2)

    arrow(ax, (0.244, 0.097), (0.264, 0.097), color="#b91c1c")
    arrow(ax, (0.462, 0.097), (0.482, 0.097), color="#b91c1c")
    arrow(ax, (0.704, 0.097), (0.724, 0.097), color="#b91c1c")

    fig.subplots_adjust(left=0.004, right=0.996, top=0.996, bottom=0.004)
    for ext, dpi in [("eps", None), ("tif", 600), ("jpeg", 300), ("png", 200)]:
        out_path = OUT / f"fig1_framework.{ext}"
        kw = {"bbox_inches": "tight", "pad_inches": 0.05}
        if dpi is not None:
            kw["dpi"] = dpi
        if ext == "tif":
            kw["pil_kwargs"] = {"compression": "tiff_lzw"}
        fig.savefig(out_path, **kw)
        print(f"Saved {out_path} ({out_path.stat().st_size / 1e3:.1f} KB)")
    plt.close(fig)


if __name__ == "__main__":
    make_fig1()
