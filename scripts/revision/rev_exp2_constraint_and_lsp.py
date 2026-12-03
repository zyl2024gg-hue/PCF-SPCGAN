"""Exp 2 (Batched A100): 10-Seed Structural Loss (Eq. 5) Deep Analysis, Modality Gap & Constraint Ablation."""

import argparse
import csv
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from batched_rev import eval_batched_classifier_logits, train_spcgan_batched
from common_rev import (
    build_split_pack,
    compute_zsl_unseen_only,
    fused_probs_from_logits,
    get_clip_cos_logits,
    get_split_specs,
    macro_seen_unseen_accuracy,
    make_seen_only_proxy_pack,
    sweep_ausuc_fused,
)
from stats_rev import paired_comparison_table, rm_anova_greenhouse_geisser

SEEDS_10 = [7, 11, 19, 23, 29, 31, 37, 41, 43, 47]
VARIANTS = [
    ("WGAN-GP only", "none", False),
    ("+L_sp (orig)", "orig", False),
    ("+L_con", "none", True),
    ("+L_sp (orig)+L_con", "orig", True),
    ("+L_sp (cross)", "cross", False),
    ("+L_sp (centered)", "centered", False),
    ("+L_sp (centered)+L_con", "centered", True),
    ("+L_sp (rank)", "rank", False),
]


def measure_modality_gap(pack):
    feats = F.normalize(pack["train_features"].float(), p=2, dim=1)
    labels = pack["train_labels"].long()
    attrs = F.normalize(pack["attributes"].float(), p=2, dim=1)
    seen = pack["seen_classes"]

    seen_a = attrs[seen]
    s_txt = seen_a @ seen_a.T
    mask_off = ~torch.eye(len(seen), dtype=torch.bool)
    txt_cross = s_txt[mask_off].numpy()

    rng = np.random.default_rng(7)
    idx = rng.choice(len(feats), size=min(2000, len(feats)), replace=False)
    sub_f = feats[idx]
    sub_y = labels[idx]
    s_vis = sub_f @ sub_f.T
    same_m = (sub_y.view(-1, 1) == sub_y.view(1, -1)) & (~torch.eye(len(idx), dtype=torch.bool))
    cross_m = sub_y.view(-1, 1) != sub_y.view(1, -1)
    vis_same = s_vis[same_m].numpy()
    vis_cross = s_vis[cross_m].numpy()

    centroids = []
    for c in seen:
        m = labels == c
        centroids.append(F.normalize(feats[m].mean(dim=0, keepdim=True), p=2, dim=1))
    centroids = torch.cat(centroids, dim=0)
    s_cent = (centroids @ centroids.T)[mask_off].numpy()
    paired_modal = F.cosine_similarity(centroids, seen_a, dim=1).numpy()

    return {
        "text_same_class_cos": 1.0,
        "text_cross_class_cos_mean": float(txt_cross.mean()),
        "text_cross_class_cos_std": float(txt_cross.std()),
        "real_vis_same_class_cos_mean": float(vis_same.mean()),
        "real_vis_same_class_cos_std": float(vis_same.std()),
        "real_vis_cross_class_cos_mean": float(vis_cross.mean()),
        "real_vis_cross_class_cos_std": float(vis_cross.std()),
        "real_centroid_cross_cos_mean": float(s_cent.mean()),
        "real_centroid_cross_cos_std": float(s_cent.std()),
        "text_vs_real_centroid_pearson": float(np.corrcoef(txt_cross, s_cent)[0, 1]),
        "cross_modal_centroid_to_text_cos_mean": float(paired_modal.mean()),
        "cross_modal_centroid_to_text_cos_std": float(paired_modal.std()),
    }


def measure_feature_geometry(real_test_feats, real_test_labels, fake_feats, fake_labels, classes):
    real_f = F.normalize(real_test_feats.float(), p=2, dim=1)
    fake_f = F.normalize(fake_feats.float(), p=2, dim=1)
    real_y = real_test_labels.long()
    fake_y = fake_labels.long()

    real_intra_cos, fake_intra_cos = [], []
    real_trace, fake_trace = [], []
    centroid_align = []
    for c in classes:
        rm = real_y == c
        fm = fake_y == c
        if rm.sum() < 2 or fm.sum() < 2:
            continue
        rf = real_f[rm]
        ff = fake_f[fm][:200]
        rs = rf @ rf.T
        fs = ff @ ff.T
        real_intra_cos.append(float(rs[~torch.eye(len(rf), dtype=torch.bool)].mean().item()))
        fake_intra_cos.append(float(fs[~torch.eye(len(ff), dtype=torch.bool)].mean().item()))
        real_trace.append(float(1.0 - (rf.mean(dim=0).norm().item() ** 2)))
        fake_trace.append(float(1.0 - (ff.mean(dim=0).norm().item() ** 2)))
        rc = F.normalize(rf.mean(dim=0, keepdim=True), p=2, dim=1)
        fc = F.normalize(ff.mean(dim=0, keepdim=True), p=2, dim=1)
        centroid_align.append(float(F.cosine_similarity(rc, fc).item()))

    return {
        "real_intra_cos": float(np.mean(real_intra_cos)),
        "fake_intra_cos": float(np.mean(fake_intra_cos)),
        "real_dispersion": float(np.mean(real_trace)),
        "fake_dispersion": float(np.mean(fake_trace)),
        "centroid_cos_to_real": float(np.mean(centroid_align)),
    }


def measure_logit_bias_from_logits(logits, weight_k, test_labels, seen_classes, unseen_classes):
    device = logits.device
    seen_idx = torch.tensor(list(seen_classes), device=device, dtype=torch.long)
    unseen_idx = torch.tensor(list(unseen_classes), device=device, dtype=torch.long)
    seen_set = set(int(c) for c in seen_classes)
    is_seen = torch.tensor([int(y) in seen_set for y in test_labels.tolist()], device=device)

    max_s_on_seen = logits[is_seen][:, seen_idx].max(dim=1).values.mean().item()
    max_u_on_seen = logits[is_seen][:, unseen_idx].max(dim=1).values.mean().item()
    max_s_on_unseen = logits[~is_seen][:, seen_idx].max(dim=1).values.mean().item()
    max_u_on_unseen = logits[~is_seen][:, unseen_idx].max(dim=1).values.mean().item()
    # weight_k has shape (D, C)
    w_norms = weight_k.norm(dim=0).detach().cpu()
    return {
        "seen_test_max_seen_logit": max_s_on_seen,
        "seen_test_max_unseen_logit": max_u_on_seen,
        "unseen_test_max_seen_logit": max_s_on_unseen,
        "unseen_test_max_unseen_logit": max_u_on_unseen,
        "unseen_logit_gap_seen_minus_unseen": max_s_on_unseen - max_u_on_unseen,
        "cls_weight_norm_seen": float(w_norms[seen_classes].mean().item()),
        "cls_weight_norm_unseen": float(w_norms[unseen_classes].mean().item()),
    }


def run_beta_diagnostic(pack, gamma, eta, device, epochs=100):
    betas = [0.0, 0.05, 0.1, 0.2, 0.5, 1.0]
    proxy_packs = [make_seen_only_proxy_pack(pack, 0.2, ps, 0.2) for ps in [7, 11, 19]]
    proto_cos_off = get_clip_cos_logits(pack["test_features"], pack["attributes"], device)
    out = []
    for beta in betas:
        p_hs = []
        for pp in proxy_packs:
            p_cos = get_clip_cos_logits(pp["test_features"], pp["attributes"], device)
            _, clf_p = train_spcgan_batched(
                pp["train_features"], pp["train_labels"], pp["attributes"],
                pp["seen_classes"], pp["unseen_classes"], seeds=[7, 11, 19],
                epochs=epochs, lsp_variant="orig", use_lcon=(beta > 0), alpha=1.0, beta=beta, device=device,
            )
            for cl in eval_batched_classifier_logits(clf_p, pp["test_features"], device):
                probs = fused_probs_from_logits(cl, p_cos, pp["seen_classes"], gamma, gamma, eta, active_classes=pp["active_classes"])
                _, _, h = macro_seen_unseen_accuracy(probs.argmax(dim=1), pp["test_labels"], pp["seen_classes"], pp["unseen_classes"])
                p_hs.append(h)

        _, clf_o = train_spcgan_batched(
            pack["train_features"], pack["train_labels"], pack["attributes"],
            pack["seen_classes"], pack["unseen_classes"], seeds=[7, 11, 19, 23, 29],
            epochs=epochs, lsp_variant="orig", use_lcon=(beta > 0), alpha=1.0, beta=beta, device=device,
        )
        o_ss, o_us, o_hs = [], [], []
        for cl in eval_batched_classifier_logits(clf_o, pack["test_features"], device):
            probs = fused_probs_from_logits(cl, proto_cos_off, pack["seen_classes"], gamma, gamma, eta)
            s, u, h = macro_seen_unseen_accuracy(probs.argmax(dim=1), pack["test_labels"], pack["seen_classes"], pack["unseen_classes"])
            o_ss.append(s); o_us.append(u); o_hs.append(h)
        out.append({
            "beta": beta,
            "proxy_H_mean": float(np.mean(p_hs)), "proxy_H_std": float(np.std(p_hs, ddof=1)),
            "official_S_mean": float(np.mean(o_ss)), "official_U_mean": float(np.mean(o_us)),
            "official_H_mean": float(np.mean(o_hs)), "official_H_std": float(np.std(o_hs, ddof=1)),
        })
        print(f"    beta={beta:4.2f} | proxy_H={np.mean(p_hs):5.2f} | target_H={np.mean(o_hs):5.2f}+/-{np.std(o_hs, ddof=1):4.2f}", flush=True)
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--full-packs-dir", default="data/full_packs")
    parser.add_argument("--exp1-proxy-json", default="outputs/revision/exp1/exp1_proxy_selected.json")
    parser.add_argument("--output-dir", default="outputs/revision/exp2")
    parser.add_argument("--datasets", default="AID,NWPU-RESISC45")
    parser.add_argument("--epochs", type=int, default=100)
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    packs_dir = Path(args.full_packs_dir)
    proxy_lookup = json.loads(Path(args.exp1_proxy_json).read_text(encoding="utf-8")) if Path(args.exp1_proxy_json).exists() else {}
    datasets = [x.strip() for x in args.datasets.split(",") if x.strip()]

    ds_cfg = {
        "AID": ("aid_clip_vitb16_full.pth", 1.8, 0.8),
        "NWPU-RESISC45": ("nwpu_clip_vitb16_full.pth", 2.0, 0.75),
    }

    for ds in datasets:
        fn, default_g, default_e = ds_cfg[ds]
        t0 = time.time()
        full_pack = torch.load(packs_dir / fn, map_location="cpu")
        spec = get_split_specs(ds)[0]
        pack = build_split_pack(full_pack, spec, prompt_key="llm_v1")
        tag = f"{ds.lower().replace('-', '_')}_clip_vitb16_{spec['name']}"
        gamma = float(proxy_lookup.get(tag, {}).get("pcf_spcgan", {}).get("gamma", default_g))
        eta = float(proxy_lookup.get(tag, {}).get("pcf_spcgan", {}).get("eta", default_e))

        print(f"\n=== Exp 2 (Batched 10-seed): {ds} | fixed gamma={gamma}, eta={eta} ===", flush=True)
        mgap = measure_modality_gap(pack)
        proto_cos = get_clip_cos_logits(pack["test_features"], pack["attributes"], device)

        ds_rows = []
        geom_summary = {}

        for vname, lsp_var, use_lcon in VARIANTS:
            _, clf_k, (fs_x_k, fs_y_k), (fu_x_k, fu_y_k) = train_spcgan_batched(
                pack["train_features"], pack["train_labels"], pack["attributes"],
                pack["seen_classes"], pack["unseen_classes"], seeds=SEEDS_10,
                epochs=args.epochs, lsp_variant=lsp_var, use_lcon=use_lcon,
                alpha=1.0, beta=0.1, device=device, return_synthetic=True,
            )
            logits_list = eval_batched_classifier_logits(clf_k, pack["test_features"], device)
            geom_u_list, geom_s_list, bias_list = [], [], []
            for k, (seed, cls_l) in enumerate(zip(SEEDS_10, logits_list)):
                probs = fused_probs_from_logits(cls_l, proto_cos, pack["seen_classes"], gamma, gamma, eta)
                s, u, h = macro_seen_unseen_accuracy(probs.argmax(dim=1), pack["test_labels"], pack["seen_classes"], pack["unseen_classes"])
                zsl_u = compute_zsl_unseen_only(probs, pack["test_labels"], pack["unseen_classes"])
                ausuc, _ = sweep_ausuc_fused(cls_l, proto_cos, pack["test_labels"], pack["seen_classes"], pack["unseen_classes"], eta=eta)
                ds_rows.append({
                    "dataset": ds, "seed": seed, "variant": vname, "gamma": gamma, "eta": eta,
                    "S": round(s, 4), "U": round(u, 4), "H": round(h, 4), "AUSUC": round(ausuc, 4), "ZSL_U": round(zsl_u, 4),
                })
                if k < 5:
                    geom_u_list.append(measure_feature_geometry(pack["test_features"], pack["test_labels"], fu_x_k[k], fu_y_k[k], pack["unseen_classes"]))
                    geom_s_list.append(measure_feature_geometry(pack["test_features"], pack["test_labels"], fs_x_k[k], fs_y_k[k], pack["seen_classes"]))
                    bias_list.append(measure_logit_bias_from_logits(cls_l, clf_k.weight.data[k], pack["test_labels"], pack["seen_classes"], pack["unseen_classes"]))

            geom_summary[vname] = {
                "unseen": {key: float(np.mean([x[key] for x in geom_u_list])) for key in geom_u_list[0]},
                "seen": {key: float(np.mean([x[key] for x in geom_s_list])) for key in geom_s_list[0]},
                "logit_bias": {key: float(np.mean([x[key] for x in bias_list])) for key in bias_list[0]},
            }
            sub = [r for r in ds_rows if r["variant"] == vname]
            gu = geom_summary[vname]["unseen"]
            print(
                f"  {vname:24s} | S={np.mean([r['S'] for r in sub]):5.2f} U={np.mean([r['U'] for r in sub]):5.2f} "
                f"H={np.mean([r['H'] for r in sub]):5.2f}+/-{np.std([r['H'] for r in sub], ddof=1):4.2f} | "
                f"AUSUC={np.mean([r['AUSUC'] for r in sub]):5.2f} | intra_cos={gu['fake_intra_cos']:.3f} (real={gu['real_intra_cos']:.3f}) | cent={gu['centroid_cos_to_real']:.3f}",
                flush=True,
            )

        vnames = [v[0] for v in VARIANTS]
        H_mat = np.array([[next(r["H"] for r in ds_rows if r["seed"] == s and r["variant"] == vn) for vn in vnames] for s in SEEDS_10])
        A_mat = np.array([[next(r["AUSUC"] for r in ds_rows if r["seed"] == s and r["variant"] == vn) for vn in vnames] for s in SEEDS_10])

        summary_rows = []
        for vn in vnames:
            sub = [r for r in ds_rows if r["variant"] == vn]
            summary_rows.append({
                "variant": vn,
                "S_mean": float(np.mean([r["S"] for r in sub])), "S_std": float(np.std([r["S"] for r in sub], ddof=1)),
                "U_mean": float(np.mean([r["U"] for r in sub])), "U_std": float(np.std([r["U"] for r in sub], ddof=1)),
                "H_mean": float(np.mean([r["H"] for r in sub])), "H_std": float(np.std([r["H"] for r in sub], ddof=1)),
                "AUSUC_mean": float(np.mean([r["AUSUC"] for r in sub])), "AUSUC_std": float(np.std([r["AUSUC"] for r in sub], ddof=1)),
            })

        beta_diag = run_beta_diagnostic(pack, gamma, eta, device, epochs=args.epochs)
        ds_report = {
            "dataset": ds, "gamma": gamma, "eta": eta,
            "modality_gap": mgap,
            "summary": summary_rows,
            "rm_anova_4orig": rm_anova_greenhouse_geisser(H_mat[:, :4]),
            "rm_anova_all8": rm_anova_greenhouse_geisser(H_mat),
            "paired_H_vs_wgan": paired_comparison_table(vnames, H_mat, ref_idx=0),
            "paired_AUSUC_vs_wgan": paired_comparison_table(vnames, A_mat, ref_idx=0),
            "geometry_and_bias": geom_summary,
            "beta_proxy_vs_official": beta_diag,
        }
        safe = ds.lower().replace("-", "_")
        with (out_dir / f"exp2_{safe}_raw_10seed.csv").open("w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(ds_rows[0].keys()))
            w.writeheader()
            w.writerows(ds_rows)
        (out_dir / f"exp2_{safe}_report.json").write_text(json.dumps(ds_report, indent=2), encoding="utf-8")
        print(f"Finished Exp 2 ({ds}) in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
