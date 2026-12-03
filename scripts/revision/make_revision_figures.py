"""Generate all data-driven publication figures for the Geocarto International Major Revision.

Produces Figures 2 through 6 in .eps, .tif (300 DPI), .jpeg (300 DPI), and .png:
  - Fig 2: S-U Tradeoff Curves & AUSUC comparison (AID & NWPU-RESISC45) [R2 Major #3]
  - Fig 3: 2x2 Unified Proxy-H(gamma, eta) Surface + Post-Hoc Proxy-vs-Target Transferability [R1-3, R2 Major #7, #8]
  - Fig 4: Structural Loss Intra-Class Spread & CLIP Modality-Gap Diagnostic [R1-2, R2 Major #11, Minor #6]
  - Fig 5: 10-Seed Averaged Normalized Confusion Matrices + Top Confusion Rates [R2 Major #12]
  - Fig 6: t-SNE of Real Test Features + Overlaid Generated Pseudo-Features [R2 Major #12, Minor #3]
"""

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from sklearn.manifold import TSNE

ROOT = Path(r"D:\zero-shot2")
REV_OUT = ROOT / "outputs" / "revision"
FIG_OUT = ROOT / "paper" / "figures_rev"
FIG_OUT.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "mathtext.fontset": "dejavusans",
    "font.size": 9.5,
    "axes.titlesize": 11.0,
    "axes.labelsize": 10.0,
    "xtick.labelsize": 8.8,
    "ytick.labelsize": 8.8,
    "legend.fontsize": 8.2,
    "axes.spines.top": False,
    "axes.spines.right": False,
})


def save_all_formats(fig, stem: str, tif_dpi=300):
    for ext, dpi in [("eps", None), ("tif", tif_dpi), ("jpeg", 300), ("png", 200)]:
        p = FIG_OUT / f"{stem}.{ext}"
        kw = {"bbox_inches": "tight", "pad_inches": 0.06}
        if dpi is not None:
            kw["dpi"] = dpi
        if ext == "tif":
            kw["pil_kwargs"] = {"compression": "tiff_lzw"}
        fig.savefig(p, **kw)
    print(f"Saved {stem}.{{eps,tif,jpeg,png}}")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Fig 2: S-U Tradeoff Curves & AUSUC (AID and NWPU-RESISC45)
# ---------------------------------------------------------------------------
def make_fig2_su_curves():
    curves_all = json.loads((REV_OUT / "exp1" / "exp1_su_curves.json").read_text(encoding="utf-8"))
    # Read AUSUC means from exp1_all_raw.csv for clean legend labels
    import csv
    raw_rows = list(csv.DictReader((REV_OUT / "exp1" / "exp1_all_raw.csv").open(encoding="utf-8")))

    def mean_ausuc(ds, bb, split, method_prefix):
        vals = [
            float(r["AUSUC"]) for r in raw_rows
            if r["dataset"] == ds and r["backbone"] == bb and r["split_name"] == split and r["method"] == method_prefix
        ]
        return float(np.mean(vals)) if vals else float("nan")

    fig, axes = plt.subplots(1, 2, figsize=(12.2, 5.0))
    panels = [
        (axes[0], "AID", "aid_clip_vitb16_v1_lex_24_6", "v1_lex_24_6", "(a) AID (24/6 target split, CLIP-ViT-B/16)"),
        (axes[1], "NWPU-RESISC45", "nwpu_resisc45_clip_vitb16_v1_lex_35_10", "v1_lex_35_10", "(b) NWPU-RESISC45 (35/10 target split, CLIP-ViT-B/16)"),
    ]
    curve_specs = [
        ("PCF-SPCGAN (centered)", "PCF-SPCGAN (centered L_sp)", "PCF-SPCGAN (centered $\\mathcal{L}_{sp}$)", "#dc2626", "-", 2.4),
        ("PCF-SPCGAN (orig)", "PCF-SPCGAN (orig)", "PCF-SPCGAN (orig. $\\mathcal{L}_{sp}$)", "#2563eb", "-", 2.2),
        ("GenFree Linear(seen)+Fusion", "GenFree Linear(seen)+Calib+Fusion", "GenFree Linear (seen) + Fusion", "#16a34a", "--", 2.0),
        ("VLM cosine", "VLM cosine", "CLIP Prototype Cosine", "#f59e0b", "-.", 1.9),
        ("TF-VAEGAN-style", "TF-VAEGAN-style (calibrated)", "TF-VAEGAN-style (single-branch)", "#7c3aed", ":", 1.8),
        ("f-CLSWGAN-style", "f-CLSWGAN-style (calibrated)", "f-CLSWGAN-style (single-branch)", "#0891b2", ":", 1.7),
        ("ESZSL", "ESZSL (calibrated)", "ESZSL", "#64748b", "--", 1.5),
        ("SAE", "SAE (calibrated)", "SAE", "#94a3b8", "-.", 1.4),
    ]

    for ax, ds, tag, sname, title in panels:
        crv_dict = curves_all.get(tag, {})
        for ckey, mname, label, col, ls, lw in curve_specs:
            if ckey not in crv_dict:
                continue
            pts = np.asarray(crv_dict[ckey], dtype=np.float64)
            aus = mean_ausuc(ds, "CLIP-ViT-B/16", sname, mname)
            lbl = f"{label} ({aus:.1f})" if np.isfinite(aus) else label
            ax.plot(pts[:, 0], pts[:, 1], color=col, linestyle=ls, linewidth=lw, label=lbl)
        ax.set_title(title, fontweight="bold", pad=8)
        ax.set_xlabel("Seen Accuracy $S$ (%)")
        ax.set_ylabel("Unseen Accuracy $U$ (%)")
        ax.set_xlim(0, 102)
        ax.set_ylim(0, 95)
        ax.grid(True, linestyle="--", alpha=0.35)
        ax.legend(loc="lower left", frameon=True, framealpha=0.92, edgecolor="#cbd5e1", title="Method (AUSUC %)", title_fontsize=8.2)

    fig.tight_layout(w_pad=2.2)
    save_all_formats(fig, "fig2_su_curves")


# ---------------------------------------------------------------------------
# Fig 3: 2x2 Proxy-H Surface + Post-Hoc Proxy-vs-Target Transferability
# ---------------------------------------------------------------------------
def make_fig3_proxy_surface():
    rep = json.loads((REV_OUT / "exp4" / "exp4_full_report.json").read_text(encoding="utf-8"))
    fig, axes = plt.subplots(2, 2, figsize=(12.2, 9.2))

    for col_idx, (ds, short) in enumerate([("AID", "AID"), ("NWPU-RESISC45", "NWPU-RESISC45")]):
        d = rep[ds]
        surf = d["surface"]
        tr = d["transferability"]
        gammas = sorted(set(r["gamma"] for r in surf))
        etas = sorted(set(r["eta"] for r in surf))
        mat = np.zeros((len(etas), len(gammas)))
        for r in surf:
            gi = gammas.index(r["gamma"])
            ei = etas.index(r["eta"])
            mat[ei, gi] = r["proxy_H_mean"]

        # Top row: Proxy-H Heatmap
        ax = axes[0, col_idx]
        im = ax.imshow(mat, origin="lower", aspect="auto", cmap="viridis")
        ax.set_xticks(range(0, len(gammas), 2))
        ax.set_xticklabels([f"{gammas[i]:g}" for i in range(0, len(gammas), 2)], rotation=45)
        ax.set_yticks(range(0, len(etas), 2))
        ax.set_yticklabels([f"{etas[i]:g}" for i in range(0, len(etas), 2)])
        ax.set_xlabel("Calibration offset $\\gamma$ (unified grid up to 5.0)")
        ax.set_ylabel("Prototype fusion weight $\\eta$")
        ax.set_title(f"({'a' if col_idx==0 else 'b'}) {short}: Seen-Only Proxy $H$ Surface (%)", fontweight="bold")
        # Mark proxy-selected optimum
        ps = tr["proxy_selected"]
        ax.scatter(
            [gammas.index(ps["gamma"])], [etas.index(ps["eta"])],
            marker="*", s=220, c="#ef4444", edgecolors="white", linewidths=1.0, zorder=5,
            label=f"Proxy-selected ($\\gamma$={ps['gamma']:g}, $\\eta$={ps['eta']:g})",
        )
        # Mark oracle optimum (post-hoc)
        ob = tr["oracle_best"]
        ax.scatter(
            [gammas.index(ob["gamma"])], [etas.index(ob["eta"])],
            marker="D", s=75, c="#fde047", edgecolors="#0f172a", linewidths=1.0, zorder=5,
            label=f"Post-hoc oracle ($\\gamma$={ob['gamma']:g}, $\\eta$={ob['eta']:g})",
        )
        ax.legend(loc="lower right", frameon=True, framealpha=0.92, fontsize=7.8)
        cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        cb.set_label("Mean Proxy $H$ (%)")

        # Bottom row: Post-Hoc Proxy H vs Target H Scatter
        ax2 = axes[1, col_idx]
        px = np.array([r["proxy_H_mean"] for r in surf])
        ty = np.array([r["target_H_mean"] for r in surf])
        et = np.array([r["eta"] for r in surf])
        sc = ax2.scatter(px, ty, c=et, cmap="plasma", s=28, alpha=0.80, edgecolors="none")
        ax2.scatter([ps["proxy_H_mean"]], [ps["target_H_mean"]], marker="*", s=240, c="#ef4444", edgecolors="#0f172a", linewidths=0.9, zorder=6, label=f"Proxy-selected (Target $H$={ps['target_H_mean']:.2f}%)")
        ax2.scatter([ob["proxy_H_mean"]], [ob["target_H_mean"]], marker="D", s=80, c="#fde047", edgecolors="#0f172a", linewidths=0.9, zorder=6, label=f"Oracle best (Target $H$={ob['target_H_mean']:.2f}%)")
        ax2.set_title(
            f"({'c' if col_idx==0 else 'd'}) {short}: Post-Hoc Transferability\n"
            f"Spearman $\\rho$={tr['spearman_rho']:.3f}, Pearson $r$={tr['pearson_r']:.3f}, Regret={tr['regret_H']:.2f} pp",
            fontweight="bold", fontsize=10.2,
        )
        ax2.set_xlabel("Seen-Only Proxy $H$ (%)")
        ax2.set_ylabel("Target Evaluation $H$ (%, 10-seed mean)")
        ax2.grid(True, linestyle="--", alpha=0.35)
        ax2.legend(loc="lower right", frameon=True, framealpha=0.92, fontsize=8.0)
        cb2 = fig.colorbar(sc, ax=ax2, fraction=0.046, pad=0.04)
        cb2.set_label("Fusion weight $\\eta$")

    fig.tight_layout(h_pad=2.2, w_pad=2.0)
    save_all_formats(fig, "fig3_proxy_surface_transfer")


# ---------------------------------------------------------------------------
# Fig 4: Structural Loss Intra-Class Spread & CLIP Modality-Gap Diagnostic
# ---------------------------------------------------------------------------
def make_fig4_lsp_geometry():
    rep_aid = json.loads((REV_OUT / "exp2" / "exp2_aid_report.json").read_text(encoding="utf-8"))
    rep_nwpu = json.loads((REV_OUT / "exp2" / "exp2_nwpu_resisc45_report.json").read_text(encoding="utf-8"))

    fig, axes = plt.subplots(1, 2, figsize=(13.6, 5.1))
    key_vars = [
        ("WGAN-GP only", "WGAN-GP"),
        ("+L_sp (orig)", "+$\\mathcal{L}_{sp}$\n(orig)"),
        ("+L_con", "+$\\mathcal{L}_{con}$"),
        ("+L_sp (orig)+L_con", "+$\\mathcal{L}_{sp}$(orig)\n+$\\mathcal{L}_{con}$"),
        ("+L_sp (cross)", "+$\\mathcal{L}_{sp}$\n(cross)"),
        ("+L_sp (centered)", "+$\\mathcal{L}_{sp}$\n(cent)"),
        ("+L_sp (centered)+L_con", "+$\\mathcal{L}_{sp}$(cent)\n+$\\mathcal{L}_{con}$"),
        ("+L_sp (rank)", "+$\\mathcal{L}_{sp}$\n(rank)"),
    ]

    for idx, (ds, rep) in enumerate([("AID", rep_aid), ("NWPU-RESISC45", rep_nwpu)]):
        ax = axes[idx]
        x = np.arange(len(key_vars))
        width = 0.36

        real_intra = rep["geometry_and_bias"]["WGAN-GP only"]["unseen"]["real_intra_cos"]
        fake_intra = [rep["geometry_and_bias"][k]["unseen"]["fake_intra_cos"] for k, _ in key_vars]
        cent_align = [rep["geometry_and_bias"][k]["unseen"]["centroid_cos_to_real"] for k, _ in key_vars]
        h_means = [next(r["H_mean"] for r in rep["summary"] if r["variant"] == k) for k, _ in key_vars]

        ax.bar(x - width / 2, fake_intra, width, color="#3b82f6", alpha=0.88, label="Generated unseen intra-class cos (closer to dashed = realistic spread)")
        ax.bar(x + width / 2, cent_align, width, color="#10b981", alpha=0.88, label="Generated-to-real unseen centroid cos (higher = better alignment)")
        ax.axhline(real_intra, color="#dc2626", linestyle="--", linewidth=1.8, label="Real unseen test intra-class cos (AID: 0.810; NWPU: 0.830)")
        ax.text(
            0.02, real_intra + 0.015, f"Real={real_intra:.3f}",
            color="#b91c1c", fontsize=7.6, fontweight="bold", ha="left",
            transform=ax.get_yaxis_transform(),
            bbox=dict(facecolor="white", alpha=0.82, edgecolor="none", pad=1.2),
        )

        ax2 = ax.twinx()
        ax2.spines["top"].set_visible(False)
        ax2.plot(x, h_means, color="#0f172a", marker="o", linewidth=2.0, markersize=6, label="10-seed Target $H$ (%)")
        ax2.set_ylabel("Target $H$ (%)", color="#0f172a")
        ax2.set_ylim(min(h_means) - 5.2, max(h_means) + 3.8)

        ax.set_xticks(x)
        ax.set_xticklabels([lbl for _, lbl in key_vars], fontsize=7.6)
        ax.set_ylabel("Cosine Similarity")
        ax.set_ylim(0.45, 1.05)
        ax.set_title(f"({'a' if idx==0 else 'b'}) {ds}: Intra-Class Collapse vs. Alignment & $H$", fontweight="bold")
        ax.grid(axis="y", linestyle="--", alpha=0.35)

        if idx == 0:
            lines1, labels1 = ax.get_legend_handles_labels()
            lines2, labels2 = ax2.get_legend_handles_labels()
            ax.legend(lines1 + lines2, labels1 + labels2, loc="lower left", fontsize=7.1, frameon=True, framealpha=0.93)

    fig.tight_layout(w_pad=2.4)
    save_all_formats(fig, "fig4_lsp_geometry")


# ---------------------------------------------------------------------------
# Fig 5: 10-Seed Averaged Normalized Confusion Matrices + Top Confusions
# ---------------------------------------------------------------------------
def make_fig5_confusion_matrices():
    rep = json.loads((REV_OUT / "exp7" / "exp7_diagnostics_10seed.json").read_text(encoding="utf-8"))
    fig = plt.figure(figsize=(16.0, 12.6))
    gs = fig.add_gridspec(
        2, 2,
        width_ratios=[1.32, 1.0],
        wspace=0.72,
        hspace=0.46,
        left=0.10,
        right=0.98,
        top=0.95,
        bottom=0.11,
    )

    for row_idx, (ds, safe) in enumerate([("AID", "aid"), ("NWPU-RESISC45", "nwpu_resisc45")]):
        d = rep[ds]
        cm = np.load(REV_OUT / "exp7" / f"{safe}_cm_mean_10seed.npy")
        cnames = d["class_names"]
        n_seen = len(d["seen_classes"])

        # Left: Full normalized 10-seed confusion matrix with seen/unseen boundary line
        ax = fig.add_subplot(gs[row_idx, 0])
        im = ax.imshow(cm, cmap="Blues", vmin=0.0, vmax=100.0, aspect="auto")
        ax.axhline(n_seen - 0.5, color="#dc2626", linewidth=1.6, linestyle="--")
        ax.axvline(n_seen - 0.5, color="#dc2626", linewidth=1.6, linestyle="--")
        fs_tick = 6.2 if len(cnames) <= 30 else 5.0
        ax.set_xticks(range(len(cnames)))
        ax.set_yticks(range(len(cnames)))
        ax.set_xticklabels(cnames, rotation=90, fontsize=fs_tick)
        ax.set_yticklabels(cnames, fontsize=fs_tick)
        ax.set_xlabel("Predicted Class (red dashed line separates Seen | Unseen)", labelpad=4)
        ax.set_ylabel("True Class")
        ax.set_title(f"({'a' if row_idx==0 else 'c'}) {ds}: 10-Seed Mean Confusion Matrix (%)", fontweight="bold", pad=8)
        cb = fig.colorbar(im, ax=ax, fraction=0.036, pad=0.02)
        cb.set_label("Rate (%)", fontsize=8.5)
        cb.ax.tick_params(labelsize=7.5)

        # Right: Top-10 off-diagonal confusion pairs (mean +/- std over 10 seeds)
        ax_b = fig.add_subplot(gs[row_idx, 1])
        top10 = d["top_confusions_10seed"][:10][::-1]
        labels = [
            f"{t['true_class']} ({t['true_split'][0].upper()}) $\\to$ {t['pred_class']} ({t['pred_split'][0].upper()})"
            for t in top10
        ]
        means = [t["rate_mean"] for t in top10]
        stds = [t["rate_std"] for t in top10]
        colors = ["#dc2626" if t["true_split"] == "unseen" else "#2563eb" for t in top10]
        y_pos = np.arange(len(top10))
        ax_b.barh(y_pos, means, xerr=stds, color=colors, alpha=0.85, capsize=3, height=0.68)
        ax_b.set_yticks(y_pos)
        ax_b.set_yticklabels(labels, fontsize=7.8)
        ax_b.set_xlabel("10-Seed Mean Confusion Rate (%) $\\pm$ std", labelpad=4)
        ax_b.set_title(f"({'b' if row_idx==0 else 'd'}) {ds}: Top-10 Off-Diagonal Confusions", fontweight="bold", pad=8)
        ax_b.grid(axis="x", linestyle="--", alpha=0.35)
        # Legend patch for red=unseen true, blue=seen true
        from matplotlib.patches import Patch
        ax_b.legend(
            handles=[Patch(color="#dc2626", label="True class = Unseen (U)"), Patch(color="#2563eb", label="True class = Seen (S)")],
            loc="lower right", fontsize=7.8, frameon=True,
        )

    save_all_formats(fig, "fig5_confusion_10seed")


# ---------------------------------------------------------------------------
# Fig 6: t-SNE of Real Test Features + Overlaid Generated Pseudo-Features
# ---------------------------------------------------------------------------
def make_fig6_tsne_overlay():
    fig, axes = plt.subplots(1, 2, figsize=(13.2, 5.6))

    # Focus on all unseen classes + top visually confusable seen neighbors so overlay is crisp & readable!
    for idx, (ds, safe, focus_seen_names) in enumerate([
        ("AID", "aid", ["DenseResidential", "MediumResidential", "Playground", "Commercial", "Bridge", "Industrial"]),
        ("NWPU-RESISC45", "nwpu_resisc45", ["ground_track_field", "dense_residential", "medium_residential", "basketball_court", "industrial_area", "harbor"]),
    ]):
        bundle = torch.load(REV_OUT / "exp7" / f"{safe}_tsne_real_and_gen.pt", map_location="cpu")
        cnames = bundle["class_names"]
        unseen_ids = list(bundle["unseen_classes"])
        seen_ids = [cnames.index(n) for n in focus_seen_names if n in cnames]
        keep_ids = set(unseen_ids + seen_ids)

        rf = F.normalize(bundle["real_test_features"].float(), p=2, dim=1)
        ry = bundle["real_test_labels"].long()
        rp = bundle["real_test_preds"].long()
        gf = F.normalize(bundle["gen_features"].float(), p=2, dim=1)
        gy = bundle["gen_labels"].long()

        # Subsample up to 40 real + 25 generated per kept class so markers are large and completely legible!
        rng = np.random.default_rng(7)
        r_feats_l, r_is_unseen, r_correct = [], [], []
        g_feats_l, g_is_unseen = [], []
        unseen_set = set(unseen_ids)

        for cid in sorted(keep_ids):
            rm = torch.where(ry == cid)[0].numpy()
            pick_r = rng.choice(rm, size=min(40, len(rm)), replace=False)
            r_feats_l.append(rf[pick_r].numpy())
            r_is_unseen.extend([cid in unseen_set] * len(pick_r))
            r_correct.extend((rp[pick_r] == ry[pick_r]).numpy().tolist())

            gm = torch.where(gy == cid)[0].numpy()
            pick_g = rng.choice(gm, size=min(25, len(gm)), replace=False)
            g_feats_l.append(gf[pick_g].numpy())
            g_is_unseen.extend([cid in unseen_set] * len(pick_g))

        X_real = np.concatenate(r_feats_l, axis=0)
        X_gen = np.concatenate(g_feats_l, axis=0)
        X_all = np.concatenate([X_real, X_gen], axis=0)
        coords = TSNE(n_components=2, init="pca", learning_rate="auto", perplexity=30, random_state=7).fit_transform(X_all)

        n_r = len(X_real)
        c_real = coords[:n_r]
        c_gen = coords[n_r:]
        r_unseen = np.array(r_is_unseen, dtype=bool)
        r_corr = np.array(r_correct, dtype=bool)
        g_unseen = np.array(g_is_unseen, dtype=bool)

        ax = axes[idx]
        # Plot real seen (correct vs incorrect)
        m_sc = (~r_unseen) & r_corr
        m_sw = (~r_unseen) & (~r_corr)
        m_uc = r_unseen & r_corr
        m_uw = r_unseen & (~r_corr)

        ax.scatter(c_real[m_sc, 0], c_real[m_sc, 1], c="#2563eb", marker="o", s=24, alpha=0.55, edgecolors="none", label="Real seen (correct)")
        ax.scatter(c_real[m_sw, 0], c_real[m_sw, 1], c="#93c5fd", marker="x", s=34, linewidths=1.3, alpha=0.85, label="Real seen (misclassified)")
        ax.scatter(c_real[m_uc, 0], c_real[m_uc, 1], c="#16a34a", marker="^", s=32, alpha=0.68, edgecolors="none", label="Real unseen (correct)")
        ax.scatter(c_real[m_uw, 0], c_real[m_uw, 1], c="#dc2626", marker="^", s=36, alpha=0.88, edgecolors="#7f1d1d", linewidths=0.4, label="Real unseen (misclassified)")

        # Overlay generated pseudo-features (distinct gold stars & orange diamonds!)
        ax.scatter(c_gen[~g_unseen, 0], c_gen[~g_unseen, 1], c="#f59e0b", marker="D", s=22, alpha=0.60, edgecolors="#78350f", linewidths=0.35, label="Generated seen pseudo-features")
        ax.scatter(c_gen[g_unseen, 0], c_gen[g_unseen, 1], c="#eab308", marker="*", s=62, alpha=0.82, edgecolors="#0f172a", linewidths=0.4, label="Generated unseen pseudo-features")

        ax.set_title(f"({'a' if idx==0 else 'b'}) {ds}: Real Test & Overlaid Generated Features (t-SNE)", fontweight="bold")
        ax.set_xticks([])
        ax.set_yticks([])
        ax.legend(loc="best", fontsize=7.6, frameon=True, framealpha=0.92, ncol=1)

    fig.tight_layout(w_pad=1.6)
    save_all_formats(fig, "fig6_tsne_real_and_gen")


def main():
    make_fig2_su_curves()
    make_fig3_proxy_surface()
    make_fig4_lsp_geometry()
    make_fig5_confusion_matrices()
    make_fig6_tsne_overlay()


if __name__ == "__main__":
    main()
