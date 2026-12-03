"""Exp 1 (Batched A100): Unified Multi-Split & Multi-Seed Main Benchmark (R1-3, R2 Major #1-#5, #13).

Runs ALL seeds simultaneously per model via mathematically identical torch.bmm batching!
Supports --splits filter for parallel multi-worker execution on the 40GB A100.
"""

import argparse
import csv
import json
import time
from pathlib import Path

import numpy as np
import torch

from batched_rev import (
    eval_batched_classifier_logits,
    train_cada_vae_batched,
    train_linear_classifiers_batched,
    train_spcgan_batched,
    train_tf_vaegan_batched,
)
from common_rev import (
    build_split_pack,
    compute_zsl_unseen_only,
    eval_single_logit_with_gamma,
    exact_ausuc_from_logits,
    fused_probs_from_logits,
    get_clip_cos_logits,
    get_eszsl_logits,
    get_sae_logits,
    get_split_specs,
    macro_seen_unseen_accuracy,
    make_seen_only_proxy_pack,
    select_best_gamma_eta_fused,
    select_best_gamma_single,
    sweep_ausuc_fused,
)

SEEDS_10 = [7, 11, 19, 23, 29, 31, 37, 41, 43, 47]
SEEDS_5 = [7, 11, 19, 23, 29]
PROXY_SPLIT_SEEDS = [7, 11, 19]
PROXY_TRAIN_SEEDS_V1 = [7, 11, 19]
PROXY_TRAIN_SEEDS_RAND = [7, 11]

COS_GAMMA_NONNEG = [0.0, 0.005, 0.01, 0.015, 0.02, 0.03, 0.04, 0.05, 0.06, 0.08, 0.10, 0.12, 0.15, 0.20]
COS_GAMMA_BIDIR = [-0.05, -0.03, -0.02, -0.015, -0.01, -0.005] + COS_GAMMA_NONNEG
ESZSL_GAMMA_GRID = [-0.4, -0.2, -0.1, -0.05, 0.0, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.5, 0.6, 0.8, 1.0, 1.2, 1.5]
GEN_SINGLE_GAMMA_GRID = [0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0, 6.0, 7.0, 8.0, 10.0, 12.0]
UNIFIED_FUSED_GAMMA = [0.0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 1.75, 2.0, 2.25, 2.5, 2.75, 3.0, 3.5, 4.0, 5.0]
UNIFIED_FUSED_ETA = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95, 1.0]
GENFREE_SEENONLY_GAMMA = [-1.0, -0.5, -0.25, 0.0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 1.75, 2.0, 2.5, 3.0, 4.0]


def eval_single_method_record(method, backbone, dataset, split_name, split_group, seed, calibrated, gamma, logits, pack, save_curve=False):
    s, u, h = eval_single_logit_with_gamma(
        logits, pack["test_labels"], pack["seen_classes"], pack["unseen_classes"], gamma
    )
    zsl_u = compute_zsl_unseen_only(logits, pack["test_labels"], pack["unseen_classes"])
    ausuc, curve = exact_ausuc_from_logits(
        logits, pack["test_labels"], pack["seen_classes"], pack["unseen_classes"]
    )
    rec = {
        "dataset": dataset, "backbone": backbone, "split_name": split_name, "split_group": split_group,
        "method": method, "calibrated": calibrated, "seed": seed, "gamma": gamma, "eta": "",
        "S": round(s, 4), "U": round(u, 4), "H": round(h, 4), "AUSUC": round(ausuc, 4), "ZSL_U": round(zsl_u, 4),
    }
    return rec, (curve if save_curve else None)


def eval_fused_method_record(
    method, backbone, dataset, split_name, split_group, seed, calibrated, gamma, eta,
    cls_logits, proto_cos, pack, cls_seen_only_mode=False, save_curve=False,
):
    probs = fused_probs_from_logits(
        cls_logits, proto_cos, pack["seen_classes"],
        gamma_cls=gamma, gamma_proto=gamma, eta=eta,
        temperature=0.07, cls_seen_only_mode=cls_seen_only_mode,
    )
    preds = probs.argmax(dim=1)
    s, u, h = macro_seen_unseen_accuracy(preds, pack["test_labels"], pack["seen_classes"], pack["unseen_classes"])
    zsl_u = compute_zsl_unseen_only(probs, pack["test_labels"], pack["unseen_classes"])
    ausuc, curve = sweep_ausuc_fused(
        cls_logits, proto_cos, pack["test_labels"], pack["seen_classes"], pack["unseen_classes"],
        eta=eta, temperature=0.07, cls_seen_only_mode=cls_seen_only_mode,
    )
    rec = {
        "dataset": dataset, "backbone": backbone, "split_name": split_name, "split_group": split_group,
        "method": method, "calibrated": calibrated, "seed": seed, "gamma": gamma, "eta": eta,
        "S": round(s, 4), "U": round(u, 4), "H": round(h, 4), "AUSUC": round(ausuc, 4), "ZSL_U": round(zsl_u, 4),
    }
    return rec, (curve if save_curve else None)


def run_split(full_pack, spec, device, run_full_baselines=True, epochs=100):
    t0 = time.time()
    dataset = full_pack["dataset"]
    backbone = full_pack["backbone"]
    split_name = spec["name"]
    split_group = spec["group"]
    pack = build_split_pack(full_pack, spec, prompt_key="llm_v1")
    is_v1 = spec["kind"] == "v1_lex"
    eval_seeds = SEEDS_10 if is_v1 else SEEDS_5
    p_train_seeds = PROXY_TRAIN_SEEDS_V1 if is_v1 else PROXY_TRAIN_SEEDS_RAND

    print(f"\n================ {dataset} | {backbone} | {split_name} (eval_seeds={len(eval_seeds)}) ================", flush=True)

    proxy_packs_det = [make_seen_only_proxy_pack(pack, 0.2, ps, 0.2) for ps in PROXY_SPLIT_SEEDS]
    proto_cos_official = get_clip_cos_logits(pack["test_features"], pack["attributes"], device)

    rows = []
    curves = {}
    proxy_selected = {}

    # A. Deterministic VLM & Embedding Baselines
    p_clip_logits = [get_clip_cos_logits(pp["test_features"], pp["attributes"], device) for pp in proxy_packs_det]
    g_clip_nonneg, h_clip_nn, _ = select_best_gamma_single(p_clip_logits, proxy_packs_det, COS_GAMMA_NONNEG)
    g_clip_bidir, h_clip_bd, _ = select_best_gamma_single(p_clip_logits, proxy_packs_det, COS_GAMMA_BIDIR)
    proxy_selected["clip_nonneg"] = {"gamma": g_clip_nonneg, "proxy_H": h_clip_nn}
    proxy_selected["clip_bidir"] = {"gamma": g_clip_bidir, "proxy_H": h_clip_bd}

    r, c = eval_single_method_record("VLM cosine", backbone, dataset, split_name, split_group, 0, "No", 0.0, proto_cos_official, pack, save_curve=is_v1)
    rows.append(r)
    if c: curves["VLM cosine"] = c
    r, _ = eval_single_method_record("VLM calibrated (g>=0)", backbone, dataset, split_name, split_group, 0, "Proxy", g_clip_nonneg, proto_cos_official, pack)
    rows.append(r)
    r, _ = eval_single_method_record("VLM calibrated (bidir)", backbone, dataset, split_name, split_group, 0, "Proxy", g_clip_bidir, proto_cos_official, pack)
    rows.append(r)

    if run_full_baselines:
        p_eszsl_logits = [get_eszsl_logits(pp, device=device) for pp in proxy_packs_det]
        g_eszsl, h_eszsl, _ = select_best_gamma_single(p_eszsl_logits, proxy_packs_det, ESZSL_GAMMA_GRID)
        proxy_selected["eszsl"] = {"gamma": g_eszsl, "proxy_H": h_eszsl}
        eszsl_off = get_eszsl_logits(pack, device=device)
        r, c = eval_single_method_record("ESZSL (uncalib)", backbone, dataset, split_name, split_group, 0, "No", 0.0, eszsl_off, pack, save_curve=is_v1)
        rows.append(r)
        if c: curves["ESZSL"] = c
        r, _ = eval_single_method_record("ESZSL (calibrated)", backbone, dataset, split_name, split_group, 0, "Proxy", g_eszsl, eszsl_off, pack)
        rows.append(r)

        p_sae_logits = [get_sae_logits(pp, device=device) for pp in proxy_packs_det]
        g_sae, h_sae, _ = select_best_gamma_single(p_sae_logits, proxy_packs_det, COS_GAMMA_BIDIR)
        proxy_selected["sae"] = {"gamma": g_sae, "proxy_H": h_sae}
        sae_off = get_sae_logits(pack, device=device)
        r, c = eval_single_method_record("SAE (uncalib)", backbone, dataset, split_name, split_group, 0, "No", 0.0, sae_off, pack, save_curve=is_v1)
        rows.append(r)
        if c: curves["SAE"] = c
        r, _ = eval_single_method_record("SAE (calibrated)", backbone, dataset, split_name, split_group, 0, "Proxy", g_sae, sae_off, pack)
        rows.append(r)

    # B. Generator-Free Controls (Batched Linear Classifiers on real seen ONLY!)
    gf_p_cls_logits, gf_p_proto_cos, gf_p_packs = [], [], []
    for pp in proxy_packs_det:
        p_cos = get_clip_cos_logits(pp["test_features"], pp["attributes"], device)
        K_p = len(p_train_seeds)
        clf_p = train_linear_classifiers_batched(
            pp["train_features"].float().to(device).unsqueeze(0).expand(K_p, -1, -1),
            pp["train_labels"].long().to(device).unsqueeze(0).expand(K_p, -1),
            pp["attributes"].size(0), seeds=p_train_seeds, epochs=50, lr=1e-3, device=device,
        )
        for lg in eval_batched_classifier_logits(clf_p, pp["test_features"], device):
            gf_p_cls_logits.append(lg)
            gf_p_proto_cos.append(p_cos)
            gf_p_packs.append(pp)

    g_gf_all, e_gf_all, h_gf_all, _ = select_best_gamma_eta_fused(
        gf_p_cls_logits, gf_p_proto_cos, gf_p_packs, UNIFIED_FUSED_GAMMA, UNIFIED_FUSED_ETA, cls_seen_only_mode=False
    )
    proxy_selected["genfree_allclass"] = {"gamma": g_gf_all, "eta": e_gf_all, "proxy_H": h_gf_all}

    g_gf_so, e_gf_so, h_gf_so, _ = select_best_gamma_eta_fused(
        gf_p_cls_logits, gf_p_proto_cos, gf_p_packs, GENFREE_SEENONLY_GAMMA, UNIFIED_FUSED_ETA, cls_seen_only_mode=True
    )
    proxy_selected["genfree_seenonly"] = {"gamma": g_gf_so, "eta": e_gf_so, "proxy_H": h_gf_so}

    # C. PCF-SPCGAN (orig) & PCF-SPCGAN (centered L_sp) — Batched Proxy Selection!
    pcf_p_cls, pcf_p_cos, pcf_p_pks = [], [], []
    pcfc_p_cls, pcfc_p_cos, pcfc_p_pks = [], [], []
    for pp in proxy_packs_det:
        p_cos = get_clip_cos_logits(pp["test_features"], pp["attributes"], device)
        _, clf_o = train_spcgan_batched(
            pp["train_features"], pp["train_labels"], pp["attributes"],
            pp["seen_classes"], pp["unseen_classes"], seeds=p_train_seeds,
            epochs=epochs, lsp_variant="orig", use_lcon=True, alpha=1.0, beta=0.1, device=device,
        )
        for lg in eval_batched_classifier_logits(clf_o, pp["test_features"], device):
            pcf_p_cls.append(lg); pcf_p_cos.append(p_cos); pcf_p_pks.append(pp)

        _, clf_c = train_spcgan_batched(
            pp["train_features"], pp["train_labels"], pp["attributes"],
            pp["seen_classes"], pp["unseen_classes"], seeds=p_train_seeds,
            epochs=epochs, lsp_variant="centered", use_lcon=True, alpha=1.0, beta=0.1, device=device,
        )
        for lg in eval_batched_classifier_logits(clf_c, pp["test_features"], device):
            pcfc_p_cls.append(lg); pcfc_p_cos.append(p_cos); pcfc_p_pks.append(pp)

    g_pcf, e_pcf, h_pcf, _ = select_best_gamma_eta_fused(pcf_p_cls, pcf_p_cos, pcf_p_pks, UNIFIED_FUSED_GAMMA, UNIFIED_FUSED_ETA)
    proxy_selected["pcf_spcgan"] = {"gamma": g_pcf, "eta": e_pcf, "proxy_H": h_pcf}

    g_pcfc, e_pcfc, h_pcfc, _ = select_best_gamma_eta_fused(pcfc_p_cls, pcfc_p_cos, pcfc_p_pks, UNIFIED_FUSED_GAMMA, UNIFIED_FUSED_ETA)
    proxy_selected["pcf_spcgan_centered"] = {"gamma": g_pcfc, "eta": e_pcfc, "proxy_H": h_pcfc}

    # Evaluate Generator-Free Controls on Target Split (all eval_seeds batched!)
    K_e = len(eval_seeds)
    clf_gf_t = train_linear_classifiers_batched(
        pack["train_features"].float().to(device).unsqueeze(0).expand(K_e, -1, -1),
        pack["train_labels"].long().to(device).unsqueeze(0).expand(K_e, -1),
        pack["attributes"].size(0), seeds=eval_seeds, epochs=50, lr=1e-3, device=device,
    )
    gf_logits_list = eval_batched_classifier_logits(clf_gf_t, pack["test_features"], device)
    for idx_s, (seed, cls_l) in enumerate(zip(eval_seeds, gf_logits_list)):
        r, c = eval_fused_method_record(
            "GenFree Linear(all)+Calib+Fusion", backbone, dataset, split_name, split_group, seed,
            "Proxy", g_gf_all, e_gf_all, cls_l, proto_cos_official, pack, cls_seen_only_mode=False, save_curve=(is_v1 and idx_s == 0),
        )
        rows.append(r)
        if c: curves["GenFree Linear(all)+Fusion"] = c

        r, c = eval_fused_method_record(
            "GenFree Linear(seen)+Calib+Fusion", backbone, dataset, split_name, split_group, seed,
            "Proxy", g_gf_so, e_gf_so, cls_l, proto_cos_official, pack, cls_seen_only_mode=True, save_curve=(is_v1 and idx_s == 0),
        )
        rows.append(r)
        if c: curves["GenFree Linear(seen)+Fusion"] = c

        r, _ = eval_fused_method_record(
            "GenFree Linear(all)+Matched(g,e)", backbone, dataset, split_name, split_group, seed,
            "Matched", g_pcf, e_pcf, cls_l, proto_cos_official, pack, cls_seen_only_mode=False,
        )
        rows.append(r)

    # Evaluate PCF-SPCGAN (orig) & PCF-SPCGAN (centered) on Target Split (all eval_seeds batched!)
    _, clf_pcf_t = train_spcgan_batched(
        pack["train_features"], pack["train_labels"], pack["attributes"],
        pack["seen_classes"], pack["unseen_classes"], seeds=eval_seeds,
        epochs=epochs, lsp_variant="orig", use_lcon=True, alpha=1.0, beta=0.1, device=device,
    )
    for idx_s, (seed, cls_l) in enumerate(zip(eval_seeds, eval_batched_classifier_logits(clf_pcf_t, pack["test_features"], device))):
        r, c = eval_fused_method_record(
            "PCF-SPCGAN (orig)", backbone, dataset, split_name, split_group, seed,
            "Proxy", g_pcf, e_pcf, cls_l, proto_cos_official, pack, save_curve=(is_v1 and idx_s == 0),
        )
        rows.append(r)
        if c: curves["PCF-SPCGAN (orig)"] = c

    _, clf_pcfc_t = train_spcgan_batched(
        pack["train_features"], pack["train_labels"], pack["attributes"],
        pack["seen_classes"], pack["unseen_classes"], seeds=eval_seeds,
        epochs=epochs, lsp_variant="centered", use_lcon=True, alpha=1.0, beta=0.1, device=device,
    )
    for idx_s, (seed, cls_l) in enumerate(zip(eval_seeds, eval_batched_classifier_logits(clf_pcfc_t, pack["test_features"], device))):
        r, c = eval_fused_method_record(
            "PCF-SPCGAN (centered L_sp)", backbone, dataset, split_name, split_group, seed,
            "Proxy", g_pcfc, e_pcfc, cls_l, proto_cos_official, pack, save_curve=(is_v1 and idx_s == 0),
        )
        rows.append(r)
        if c: curves["PCF-SPCGAN (centered)"] = c

    # D. Generative Baselines (Batched proxy + Batched target!)
    if run_full_baselines:
        for label, kind in [("f-CLSWGAN-style", "fclswgan"), ("CADA-VAE-style", "cadavae"), ("TF-VAEGAN-style", "tfvaegan")]:
            p_logits, p_pcos, p_pks = [], [], []
            for pp in proxy_packs_det:
                p_cos = get_clip_cos_logits(pp["test_features"], pp["attributes"], device)
                if kind == "fclswgan":
                    _, cb = train_spcgan_batched(
                        pp["train_features"], pp["train_labels"], pp["attributes"],
                        pp["seen_classes"], pp["unseen_classes"], seeds=p_train_seeds,
                        epochs=epochs, lsp_variant="none", use_lcon=False, alpha=0.0, beta=0.0, device=device,
                    )
                elif kind == "cadavae":
                    cb = train_cada_vae_batched(pp, seeds=p_train_seeds, epochs=epochs, device=device)
                elif kind == "tfvaegan":
                    cb = train_tf_vaegan_batched(pp, seeds=p_train_seeds, epochs=epochs, device=device)
                for lg in eval_batched_classifier_logits(cb, pp["test_features"], device):
                    p_logits.append(lg); p_pcos.append(p_cos); p_pks.append(pp)

            g_single, h_single, _ = select_best_gamma_single(p_logits, p_pks, GEN_SINGLE_GAMMA_GRID)
            g_fus, e_fus, h_fus, _ = select_best_gamma_eta_fused(p_logits, p_pcos, p_pks, UNIFIED_FUSED_GAMMA, UNIFIED_FUSED_ETA)
            proxy_selected[kind] = {
                "gamma_single": g_single, "proxy_H_single": h_single,
                "gamma_fused": g_fus, "eta_fused": e_fus, "proxy_H_fused": h_fus,
            }

            if kind == "fclswgan":
                _, cb_t = train_spcgan_batched(
                    pack["train_features"], pack["train_labels"], pack["attributes"],
                    pack["seen_classes"], pack["unseen_classes"], seeds=eval_seeds,
                    epochs=epochs, lsp_variant="none", use_lcon=False, alpha=0.0, beta=0.0, device=device,
                )
            elif kind == "cadavae":
                cb_t = train_cada_vae_batched(pack, seeds=eval_seeds, epochs=epochs, device=device)
            elif kind == "tfvaegan":
                cb_t = train_tf_vaegan_batched(pack, seeds=eval_seeds, epochs=epochs, device=device)

            for idx_s, (seed, cls_l) in enumerate(zip(eval_seeds, eval_batched_classifier_logits(cb_t, pack["test_features"], device))):
                r, c = eval_single_method_record(
                    f"{label} (uncalib)", backbone, dataset, split_name, split_group, seed,
                    "No", 0.0, cls_l, pack, save_curve=(is_v1 and idx_s == 0),
                )
                rows.append(r)
                if c: curves[label] = c

                r, _ = eval_single_method_record(
                    f"{label} (calibrated)", backbone, dataset, split_name, split_group, seed,
                    "Proxy", g_single, cls_l, pack,
                )
                rows.append(r)

                r, c_f = eval_fused_method_record(
                    f"{label} + Calib + Fusion", backbone, dataset, split_name, split_group, seed,
                    "Proxy", g_fus, e_fus, cls_l, proto_cos_official, pack, save_curve=(is_v1 and idx_s == 0),
                )
                rows.append(r)
                if c_f: curves[f"{label}+Fusion"] = c_f

    print(f"Completed {dataset} | {backbone} | {split_name} in {time.time()-t0:.1f}s ({len(rows)} rows)", flush=True)
    by_m = {}
    for r in rows:
        by_m.setdefault(r["method"], []).append(r)
    for m, mrows in by_m.items():
        hs = [x["H"] for x in mrows]
        aus = [x["AUSUC"] for x in mrows]
        ss = [x["S"] for x in mrows]
        us = [x["U"] for x in mrows]
        zs = [x["ZSL_U"] for x in mrows]
        print(
            f"  {m:35s} | n={len(mrows):2d} | S={np.mean(ss):5.2f} U={np.mean(us):5.2f} "
            f"H={np.mean(hs):5.2f}+/-{np.std(hs, ddof=1) if len(hs)>1 else 0:4.2f} | "
            f"AUSUC={np.mean(aus):5.2f} | ZSL_U={np.mean(zs):5.2f}",
            flush=True,
        )
    return rows, proxy_selected, curves


def merge_all_cached(out_dir: Path):
    """Merge all per-split JSONs in out_dir into combined CSV/JSON files."""
    all_rows, all_proxy, all_curves = [], {}, {}
    for p in sorted(out_dir.glob("*.json")):
        if p.name.startswith("exp1_"):
            continue
        d = json.loads(p.read_text(encoding="utf-8"))
        tag = p.stem
        all_rows.extend(d["rows"])
        all_proxy[tag] = d["proxy_selected"]
        if d.get("curves"):
            all_curves[tag] = d["curves"]
    if all_rows:
        with (out_dir / "exp1_all_raw.csv").open("w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(all_rows[0].keys()))
            w.writeheader()
            w.writerows(all_rows)
    (out_dir / "exp1_proxy_selected.json").write_text(json.dumps(all_proxy, indent=2), encoding="utf-8")
    (out_dir / "exp1_su_curves.json").write_text(json.dumps(all_curves), encoding="utf-8")
    print(f"Merged {len(all_proxy)} splits ({len(all_rows)} rows) into {out_dir}", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--full-packs-dir", default="data/full_packs")
    parser.add_argument("--output-dir", default="outputs/revision/exp1")
    parser.add_argument("--datasets", default="AID,NWPU-RESISC45")
    parser.add_argument("--backbones", default="clip_vitb16,remoteclip_vitb32")
    parser.add_argument("--splits", default="", help="Optional comma-separated split names filter.")
    parser.add_argument("--merge-only", action="store_true")
    parser.add_argument("--epochs", type=int, default=100)
    args = parser.parse_args()

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if args.merge_only:
        merge_all_cached(out_dir)
        return

    device = "cuda" if torch.cuda.is_available() else "cpu"
    packs_dir = Path(args.full_packs_dir)
    datasets = [x.strip() for x in args.datasets.split(",") if x.strip()]
    backbones = [x.strip() for x in args.backbones.split(",") if x.strip()]
    split_filter = {x.strip() for x in args.splits.split(",") if x.strip()}

    pack_map = {
        ("AID", "clip_vitb16"): packs_dir / "aid_clip_vitb16_full.pth",
        ("AID", "remoteclip_vitb32"): packs_dir / "aid_remoteclip_vitb32_full.pth",
        ("NWPU-RESISC45", "clip_vitb16"): packs_dir / "nwpu_clip_vitb16_full.pth",
        ("NWPU-RESISC45", "remoteclip_vitb32"): packs_dir / "nwpu_remoteclip_vitb32_full.pth",
    }

    for ds in datasets:
        specs = get_split_specs(ds)
        if split_filter:
            specs = [s for s in specs if s["name"] in split_filter]
        for bb in backbones:
            full_pack = torch.load(pack_map[(ds, bb)], map_location="cpu")
            for spec in specs:
                run_full_bl = (bb == "clip_vitb16") or (spec["kind"] == "v1_lex")
                tag = f"{ds.lower().replace('-', '_')}_{bb}_{spec['name']}"
                split_json = out_dir / f"{tag}.json"
                if split_json.exists():
                    print(f"[RESUME] Skipping completed {split_json}", flush=True)
                    continue
                rows, p_sel, crv = run_split(full_pack, spec, device, run_full_baselines=run_full_bl, epochs=args.epochs)
                split_json.write_text(
                    json.dumps({"rows": rows, "proxy_selected": p_sel, "curves": crv}, indent=2),
                    encoding="utf-8",
                )


if __name__ == "__main__":
    main()
