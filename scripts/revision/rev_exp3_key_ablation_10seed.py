"""Exp 3 (Batched A100): 10-Seed Key-Module Ablation with Informative Generator-Free References."""

import argparse
import csv
import json
import time
from pathlib import Path

import numpy as np
import torch

from batched_rev import (
    eval_batched_classifier_logits,
    train_linear_classifiers_batched,
    train_spcgan_batched,
)
from common_rev import (
    build_split_pack,
    eval_single_logit_with_gamma,
    exact_ausuc_from_logits,
    fused_probs_from_logits,
    get_clip_cos_logits,
    get_split_specs,
    macro_seen_unseen_accuracy,
    sweep_ausuc_fused,
)
from stats_rev import paired_comparison_table, rm_anova_greenhouse_geisser

SEEDS_10 = [7, 11, 19, 23, 29, 31, 37, 41, 43, 47]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--full-packs-dir", default="data/full_packs")
    parser.add_argument("--exp1-proxy-json", default="outputs/revision/exp1/exp1_proxy_selected.json")
    parser.add_argument("--output-dir", default="outputs/revision/exp3")
    parser.add_argument("--epochs", type=int, default=100)
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    packs_dir = Path(args.full_packs_dir)
    proxy_lookup = json.loads(Path(args.exp1_proxy_json).read_text(encoding="utf-8")) if Path(args.exp1_proxy_json).exists() else {}

    all_rows = []
    report = {}

    for ds, fn in [("AID", "aid_clip_vitb16_full.pth"), ("NWPU-RESISC45", "nwpu_clip_vitb16_full.pth")]:
        t0 = time.time()
        full_pack = torch.load(packs_dir / fn, map_location="cpu")
        spec = get_split_specs(ds)[0]
        pack = build_split_pack(full_pack, spec, prompt_key="llm_v1")
        tag = f"{ds.lower().replace('-', '_')}_clip_vitb16_{spec['name']}"
        pinfo = proxy_lookup.get(tag, {})

        g_pcf = float(pinfo.get("pcf_spcgan", {}).get("gamma", 1.8 if ds == "AID" else 2.0))
        e_pcf = float(pinfo.get("pcf_spcgan", {}).get("eta", 0.8 if ds == "AID" else 0.75))
        g_pcfc = float(pinfo.get("pcf_spcgan_centered", {}).get("gamma", g_pcf))
        e_pcfc = float(pinfo.get("pcf_spcgan_centered", {}).get("eta", e_pcf))
        g_gf_so = float(pinfo.get("genfree_seenonly", {}).get("gamma", 0.5))
        e_gf_so = float(pinfo.get("genfree_seenonly", {}).get("eta", 0.75))
        g_gf_all = float(pinfo.get("genfree_allclass", {}).get("gamma", g_pcf))
        e_gf_all = float(pinfo.get("genfree_allclass", {}).get("eta", e_pcf))
        g_clip = float(pinfo.get("clip_nonneg", {}).get("gamma", 0.0))

        proto_cos = get_clip_cos_logits(pack["test_features"], pack["attributes"], device)
        s_clip, u_clip, h_clip = eval_single_logit_with_gamma(
            proto_cos, pack["test_labels"], pack["seen_classes"], pack["unseen_classes"], g_clip
        )
        ausuc_clip, _ = exact_ausuc_from_logits(proto_cos, pack["test_labels"], pack["seen_classes"], pack["unseen_classes"])

        print(f"\n=== Exp 3 (Batched 10-seed key ablation): {ds} | g_pcf={g_pcf}, e_pcf={e_pcf} ===", flush=True)
        K = len(SEEDS_10)

        # Batched GenFree real-only linear classifiers
        clf_real = train_linear_classifiers_batched(
            pack["train_features"].float().to(device).unsqueeze(0).expand(K, -1, -1),
            pack["train_labels"].long().to(device).unsqueeze(0).expand(K, -1),
            pack["attributes"].size(0), seeds=SEEDS_10, epochs=50, lr=1e-3, device=device,
        )
        rl_list = eval_batched_classifier_logits(clf_real, pack["test_features"], device)

        # Batched SPCGAN (orig) & SPCGAN (centered)
        _, clf_g = train_spcgan_batched(
            pack["train_features"], pack["train_labels"], pack["attributes"],
            pack["seen_classes"], pack["unseen_classes"], seeds=SEEDS_10,
            epochs=args.epochs, lsp_variant="orig", use_lcon=True, alpha=1.0, beta=0.1, device=device,
        )
        gl_list = eval_batched_classifier_logits(clf_g, pack["test_features"], device)

        _, clf_gc = train_spcgan_batched(
            pack["train_features"], pack["train_labels"], pack["attributes"],
            pack["seen_classes"], pack["unseen_classes"], seeds=SEEDS_10,
            epochs=args.epochs, lsp_variant="centered", use_lcon=True, alpha=1.0, beta=0.1, device=device,
        )
        glc_list = eval_batched_classifier_logits(clf_gc, pack["test_features"], device)

        variants_order = [
            "Calibrated CLIP (gen-free)",
            "GenFree Linear(all)+Matched",
            "GenFree Linear(all)+Proxy",
            "GenFree Linear(seen)+Proxy",
            "Full-train (no calib/fusion)",
            "+Calib only",
            "+Fusion only",
            "+Calib+Fusion (PCF-SPCGAN)",
            "+Calib+Fusion (centered L_sp)",
        ]

        ds_rows = []
        for seed, rl, gl, glc in zip(SEEDS_10, rl_list, gl_list, glc_list):
            ds_rows.append({"dataset": ds, "seed": seed, "variant": "Calibrated CLIP (gen-free)", "mode": "Eval (gen-free)", "S": s_clip, "U": u_clip, "H": h_clip, "AUSUC": ausuc_clip})

            for vname, g_use, e_use, so_mode in [
                ("GenFree Linear(all)+Matched", g_pcf, e_pcf, False),
                ("GenFree Linear(all)+Proxy", g_gf_all, e_gf_all, False),
                ("GenFree Linear(seen)+Proxy", g_gf_so, e_gf_so, True),
            ]:
                pr = fused_probs_from_logits(rl, proto_cos, pack["seen_classes"], g_use, g_use, e_use, cls_seen_only_mode=so_mode)
                s, u, h = macro_seen_unseen_accuracy(pr.argmax(dim=1), pack["test_labels"], pack["seen_classes"], pack["unseen_classes"])
                aus, _ = sweep_ausuc_fused(rl, proto_cos, pack["test_labels"], pack["seen_classes"], pack["unseen_classes"], eta=e_use, cls_seen_only_mode=so_mode)
                ds_rows.append({"dataset": ds, "seed": seed, "variant": vname, "mode": "Train+Eval (gen-free)", "S": s, "U": u, "H": h, "AUSUC": aus})

            aus_gl, _ = exact_ausuc_from_logits(gl, pack["test_labels"], pack["seen_classes"], pack["unseen_classes"])
            for vname, mode, g_use, e_use in [
                ("Full-train (no calib/fusion)", "Train", 0.0, 0.0),
                ("+Calib only", "Eval", g_pcf, 0.0),
                ("+Fusion only", "Eval", 0.0, e_pcf),
                ("+Calib+Fusion (PCF-SPCGAN)", "Eval", g_pcf, e_pcf),
            ]:
                pr = fused_probs_from_logits(gl, proto_cos, pack["seen_classes"], g_use, g_use, e_use)
                s, u, h = macro_seen_unseen_accuracy(pr.argmax(dim=1), pack["test_labels"], pack["seen_classes"], pack["unseen_classes"])
                aus = aus_gl if e_use == 0.0 else sweep_ausuc_fused(gl, proto_cos, pack["test_labels"], pack["seen_classes"], pack["unseen_classes"], eta=e_use)[0]
                ds_rows.append({"dataset": ds, "seed": seed, "variant": vname, "mode": mode, "S": s, "U": u, "H": h, "AUSUC": aus})

            pr = fused_probs_from_logits(glc, proto_cos, pack["seen_classes"], g_pcfc, g_pcfc, e_pcfc)
            s, u, h = macro_seen_unseen_accuracy(pr.argmax(dim=1), pack["test_labels"], pack["seen_classes"], pack["unseen_classes"])
            aus, _ = sweep_ausuc_fused(glc, proto_cos, pack["test_labels"], pack["seen_classes"], pack["unseen_classes"], eta=e_pcfc)
            ds_rows.append({"dataset": ds, "seed": seed, "variant": "+Calib+Fusion (centered L_sp)", "mode": "Train+Eval", "S": s, "U": u, "H": h, "AUSUC": aus})

        all_rows.extend(ds_rows)
        H_mat = np.array([[next(r["H"] for r in ds_rows if r["seed"] == s and r["variant"] == vn) for vn in variants_order] for s in SEEDS_10])
        A_mat = np.array([[next(r["AUSUC"] for r in ds_rows if r["seed"] == s and r["variant"] == vn) for vn in variants_order] for s in SEEDS_10])

        summary = []
        for vn in variants_order:
            sub = [r for r in ds_rows if r["variant"] == vn]
            sr = {
                "variant": vn, "mode": sub[0]["mode"], "runs": len(sub),
                "S_mean": float(np.mean([r["S"] for r in sub])), "S_std": float(np.std([r["S"] for r in sub], ddof=1)),
                "U_mean": float(np.mean([r["U"] for r in sub])), "U_std": float(np.std([r["U"] for r in sub], ddof=1)),
                "H_mean": float(np.mean([r["H"] for r in sub])), "H_std": float(np.std([r["H"] for r in sub], ddof=1)),
                "AUSUC_mean": float(np.mean([r["AUSUC"] for r in sub])), "AUSUC_std": float(np.std([r["AUSUC"] for r in sub], ddof=1)),
            }
            summary.append(sr)
            print(f"  {vn:32s} | S={sr['S_mean']:5.2f} U={sr['U_mean']:5.2f} H={sr['H_mean']:5.2f}+/-{sr['H_std']:4.2f} | AUSUC={sr['AUSUC_mean']:5.2f}", flush=True)

        report[ds] = {
            "summary": summary,
            "rm_anova_eval4": rm_anova_greenhouse_geisser(H_mat[:, 4:8]),
            "rm_anova_informative": rm_anova_greenhouse_geisser(H_mat[:, [2, 3, 7, 8]]),
            "paired_H_vs_GenFree_seen": paired_comparison_table(variants_order, H_mat, ref_idx=3),
            "paired_H_vs_GenFree_all": paired_comparison_table(variants_order, H_mat, ref_idx=2),
            "paired_H_vs_CalibCLIP": paired_comparison_table(variants_order, H_mat, ref_idx=0),
            "paired_AUSUC_vs_GenFree_seen": paired_comparison_table(variants_order, A_mat, ref_idx=3),
        }
        print(f"Finished Exp 3 for {ds} in {time.time()-t0:.1f}s", flush=True)

    with (out_dir / "exp3_raw_10seed.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(all_rows[0].keys()))
        w.writeheader()
        w.writerows(all_rows)
    (out_dir / "exp3_full_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nSaved Exp 3 outputs to {out_dir}", flush=True)


if __name__ == "__main__":
    main()
