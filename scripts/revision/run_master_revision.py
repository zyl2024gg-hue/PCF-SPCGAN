"""Master Super-Batched Revision Runner (Exp 1 - Exp 7) with Zero Redundancy & Checkpointing.

Executes clean TF32 super-batched GPU jobs (K=30..40) with zero multi-process GPU thrashing,
reusing exact 10-seed v1_lex models across Exp 1, Exp 3, Exp 4, and Exp 7.

Phases (selectable via --phases):
  - p1_aid_clip   : Exp 1 (AID CLIP: v1 + 5x24/6 + 5x25/5) + AID Exp 3 + Exp 4 + Exp 7
  - p1_nwpu_clip  : Exp 1 (NWPU CLIP: v1 + 5x35/10) + NWPU Exp 3 + Exp 4 + Exp 7
  - p1_aid_rclip  : Exp 1 (AID RemoteCLIP: v1 + 5x24/6 + 5x25/5)
  - p1_nwpu_rclip : Exp 1 (NWPU RemoteCLIP: v1 + 5x35/10)
  - p2_exp2_aid   : Exp 2 (AID 8 structural-loss variants x 10 seeds + modality gap + beta diag)
  - p2_exp2_nwpu  : Exp 2 (NWPU 8 structural-loss variants x 10 seeds + modality gap + beta diag)
  - p3_exp5       : Exp 5 (Pseudo-feature ratio, alpha, tau sensitivity + runtime profiling)
  - p3_exp6       : Exp 6 (4-prompt ablation on AID & NWPU for CLIP & RemoteCLIP)
"""

import argparse
import csv
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from scipy import stats

from batched_rev import (
    eval_batched_classifier_logits,
    train_linear_classifiers_batched,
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
from stats_rev import (
    bootstrap_mean_diff_ci,
    exact_paired_permutation_test,
    paired_comparison_table,
    rm_anova_greenhouse_geisser,
)
from superbatch_rev import (
    enable_a100_tf32,
    run_cada_vae_superbatch,
    run_spcgan_superbatch,
    run_tf_vaegan_superbatch,
)

SEEDS_10 = [7, 11, 19, 23, 29, 31, 37, 41, 43, 47]
SEEDS_5 = [7, 11, 19, 23, 29]
PROXY_SPLIT_SEEDS = [7, 11, 19]

COS_GAMMA_NONNEG = [0.0, 0.005, 0.01, 0.015, 0.02, 0.03, 0.04, 0.05, 0.06, 0.08, 0.10, 0.12, 0.15, 0.20]
COS_GAMMA_BIDIR = [-0.05, -0.03, -0.02, -0.015, -0.01, -0.005] + COS_GAMMA_NONNEG
ESZSL_GAMMA_GRID = [-0.4, -0.2, -0.1, -0.05, 0.0, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.5, 0.6, 0.8, 1.0, 1.2, 1.5]
GEN_SINGLE_GAMMA_GRID = [0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0, 6.0, 7.0, 8.0, 10.0, 12.0]
UNIFIED_FUSED_GAMMA = [0.0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 1.75, 2.0, 2.25, 2.5, 2.75, 3.0, 3.5, 4.0, 5.0]
UNIFIED_FUSED_ETA = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95, 1.0]
GENFREE_SEENONLY_GAMMA = [-1.0, -0.5, -0.25, 0.0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 1.75, 2.0, 2.5, 3.0, 4.0]

DECOUPLED_G_CLS = [0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0]
DECOUPLED_G_PROTO = [-1.0, -0.5, -0.25, 0.0, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 2.5, 3.0]
DECOUPLED_ETA = [0.2, 0.4, 0.5, 0.6, 0.7, 0.75, 0.8, 0.85, 0.9]
TEMP_GRID = [0.01, 0.02, 0.03, 0.05, 0.07, 0.10, 0.15, 0.20]

EXP2_VARIANTS = [
    ("WGAN-GP only", "none", False),
    ("+L_sp (orig)", "orig", False),
    ("+L_con", "none", True),
    ("+L_sp (orig)+L_con", "orig", True),
    ("+L_sp (cross)", "cross", False),
    ("+L_sp (centered)", "centered", False),
    ("+L_sp (centered)+L_con", "centered", True),
    ("+L_sp (rank)", "rank", False),
]


def eval_single_rec(method, bb, ds, sname, sgrp, seed, cal, g, logits, pack, save_curve=False):
    s, u, h = eval_single_logit_with_gamma(logits, pack["test_labels"], pack["seen_classes"], pack["unseen_classes"], g)
    zu = compute_zsl_unseen_only(logits, pack["test_labels"], pack["unseen_classes"])
    aus, crv = exact_ausuc_from_logits(logits, pack["test_labels"], pack["seen_classes"], pack["unseen_classes"])
    return {
        "dataset": ds, "backbone": bb, "split_name": sname, "split_group": sgrp,
        "method": method, "calibrated": cal, "seed": seed, "gamma": g, "eta": "",
        "S": round(s, 4), "U": round(u, 4), "H": round(h, 4), "AUSUC": round(aus, 4), "ZSL_U": round(zu, 4),
    }, (crv if save_curve else None)


def eval_fused_rec(method, bb, ds, sname, sgrp, seed, cal, g, e, cls_l, p_cos, pack, seen_only=False, save_curve=False):
    pr = fused_probs_from_logits(cls_l, p_cos, pack["seen_classes"], g, g, e, temperature=0.07, cls_seen_only_mode=seen_only)
    s, u, h = macro_seen_unseen_accuracy(pr.argmax(dim=1), pack["test_labels"], pack["seen_classes"], pack["unseen_classes"])
    zu = compute_zsl_unseen_only(pr, pack["test_labels"], pack["unseen_classes"])
    aus, crv = sweep_ausuc_fused(cls_l, p_cos, pack["test_labels"], pack["seen_classes"], pack["unseen_classes"], eta=e, temperature=0.07, cls_seen_only_mode=seen_only)
    return {
        "dataset": ds, "backbone": bb, "split_name": sname, "split_group": sgrp,
        "method": method, "calibrated": cal, "seed": seed, "gamma": g, "eta": e,
        "S": round(s, 4), "U": round(u, 4), "H": round(h, 4), "AUSUC": round(aus, 4), "ZSL_U": round(zu, 4),
    }, (crv if save_curve else None)


# =============================================================================
# PHASE 1: Multi-Split Exp 1 + Reused Exp 3 / Exp 4 / Exp 7 on CLIP v1_lex!
# =============================================================================
def run_phase1_backbone(ds: str, bb_key: str, full_packs_dir: Path, out_root: Path, device: str, proxy_epochs: int = 50, target_epochs: int = 100):
    t_phase = time.time()
    fn_map = {
        ("AID", "clip_vitb16"): "aid_clip_vitb16_full.pth",
        ("AID", "remoteclip_vitb32"): "aid_remoteclip_vitb32_full.pth",
        ("NWPU-RESISC45", "clip_vitb16"): "nwpu_clip_vitb16_full.pth",
        ("NWPU-RESISC45", "remoteclip_vitb32"): "nwpu_remoteclip_vitb32_full.pth",
    }
    full_pack = torch.load(full_packs_dir / fn_map[(ds, bb_key)], map_location="cpu")
    bb_name = full_pack["backbone"]
    specs = get_split_specs(ds)
    exp1_dir = out_root / "exp1"
    exp1_dir.mkdir(parents=True, exist_ok=True)

    # Check if already completed (for clean resumption)
    safe_ds = ds.lower().replace("-", "_")
    done_marker = exp1_dir / f"_done_{safe_ds}_{bb_key}.flag"
    if done_marker.exists():
        print(f"[RESUME] Phase 1 ({ds} | {bb_name}) already complete!", flush=True)
        return

    print(f"\n==================================================================", flush=True)
    print(f"PHASE 1: {ds} | {bb_name} | {len(specs)} splits (proxy={proxy_epochs}ep, target={target_epochs}ep)", flush=True)
    print(f"==================================================================", flush=True)

    # Build all split packs & seen-only proxy packs upfront
    packs = {}
    proxy_packs_map = {}
    for spec in specs:
        sn = spec["name"]
        pk = build_split_pack(full_pack, spec, prompt_key="llm_v1")
        packs[sn] = pk
        proxy_packs_map[sn] = [make_seen_only_proxy_pack(pk, 0.2, ps, 0.2) for ps in PROXY_SPLIT_SEEDS]

    # 1. Queue ALL Proxy SPCGAN/f-CLSWGAN jobs across ALL splits into ONE super-batch!
    p_spc_jobs, p_spc_meta = [], []
    p_tf_jobs, p_tf_meta = [], []
    p_ca_jobs, p_ca_meta = [], []

    for spec in specs:
        sn = spec["name"]
        is_v1 = spec["kind"] == "v1_lex"
        run_bl = (bb_key == "clip_vitb16") or is_v1
        p_seeds = [7, 11, 19] if is_v1 else [7, 11]
        for pi, pp in enumerate(proxy_packs_map[sn]):
            # Always proxy-select PCF-orig and PCF-centered
            for mtag, lsp_v, a_val, b_val in [
                ("pcf_orig", "orig", 1.0, 0.1),
                ("pcf_cent", "centered", 1.0, 0.1),
            ]:
                for ts in p_seeds:
                    p_spc_jobs.append({
                        "train_features": pp["train_features"], "train_labels": pp["train_labels"],
                        "attributes": pp["attributes"], "seen_classes": pp["seen_classes"],
                        "unseen_classes": pp["unseen_classes"], "test_features": pp["test_features"],
                        "seed": ts, "alpha": a_val, "beta": b_val, "lsp_variant": lsp_v,
                    })
                    p_spc_meta.append((sn, pi, mtag, ts))
            if run_bl:
                for ts in [7, 11]:
                    p_spc_jobs.append({
                        "train_features": pp["train_features"], "train_labels": pp["train_labels"],
                        "attributes": pp["attributes"], "seen_classes": pp["seen_classes"],
                        "unseen_classes": pp["unseen_classes"], "test_features": pp["test_features"],
                        "seed": ts, "alpha": 0.0, "beta": 0.0, "lsp_variant": "none",
                    })
                    p_spc_meta.append((sn, pi, "fclswgan", ts))
                # 1 seed x 3 proxy splits = 3 proxy runs for TF-VAEGAN & CADA-VAE (or 2 seeds on v1)
                for ts in ([7, 11] if is_v1 else [7]):
                    base_j = {
                        "train_features": pp["train_features"], "train_labels": pp["train_labels"],
                        "attributes": pp["attributes"], "seen_classes": pp["seen_classes"],
                        "unseen_classes": pp["unseen_classes"], "test_features": pp["test_features"],
                        "seed": ts,
                    }
                    p_tf_jobs.append(base_j); p_tf_meta.append((sn, pi, "tfvaegan", ts))
                    p_ca_jobs.append(base_j); p_ca_meta.append((sn, pi, "cadavae", ts))

    t0 = time.time()
    print(f"  [1/6] Running {len(p_spc_jobs)} Proxy SPCGAN/f-CLSWGAN jobs ({proxy_epochs}ep super-batched)...", flush=True)
    p_spc_res = run_spcgan_superbatch(p_spc_jobs, epochs=proxy_epochs, device=device, chunk_size=36)
    print(f"        Done in {time.time()-t0:.1f}s!", flush=True)

    t0 = time.time()
    print(f"  [2/6] Running {len(p_tf_jobs)} Proxy TF-VAEGAN & {len(p_ca_jobs)} Proxy CADA-VAE jobs ({proxy_epochs}ep)...", flush=True)
    p_tf_res = run_tf_vaegan_superbatch(p_tf_jobs, epochs=proxy_epochs, device=device, chunk_size=30) if p_tf_jobs else []
    p_ca_res = run_cada_vae_superbatch(p_ca_jobs, epochs=proxy_epochs, device=device, chunk_size=40) if p_ca_jobs else []
    print(f"        Done in {time.time()-t0:.1f}s!", flush=True)

    # Organize proxy logits by (split_name, mtag)
    proxy_logits_by = {}
    for meta, res in list(zip(p_spc_meta, p_spc_res)) + list(zip(p_tf_meta, p_tf_res)) + list(zip(p_ca_meta, p_ca_res)):
        sn, pi, mtag, ts = meta
        proxy_logits_by.setdefault((sn, mtag), []).append((pi, res["test_logits"].to(device)))

    # Select optimal proxy hyperparameters for EVERY split & EVERY method!
    proxy_selected_map = {}
    v1_proxy_cache = {}  # Keep v1_lex proxy logits for Exp 4!

    t0 = time.time()
    print(f"  [3/6] Computing proxy grid selection (VLM, ESZSL, SAE, GenFree, PCF, Baselines)...", flush=True)
    for spec in specs:
        sn = spec["name"]
        pk = packs[sn]
        pps = proxy_packs_map[sn]
        is_v1 = spec["kind"] == "v1_lex"
        run_bl = (bb_key == "clip_vitb16") or is_v1
        p_cos_list = [get_clip_cos_logits(pp["test_features"], pp["attributes"], device) for pp in pps]
        psel = {}

        # VLM cosine calibration
        g_nn, h_nn, _ = select_best_gamma_single(p_cos_list, pps, COS_GAMMA_NONNEG)
        g_bd, h_bd, _ = select_best_gamma_single(p_cos_list, pps, COS_GAMMA_BIDIR)
        psel["clip_nonneg"] = {"gamma": g_nn, "proxy_H": h_nn}
        psel["clip_bidir"] = {"gamma": g_bd, "proxy_H": h_bd}

        if run_bl:
            g_es, h_es, _ = select_best_gamma_single([get_eszsl_logits(pp, device=device) for pp in pps], pps, ESZSL_GAMMA_GRID)
            psel["eszsl"] = {"gamma": g_es, "proxy_H": h_es}
            g_sa, h_sa, _ = select_best_gamma_single([get_sae_logits(pp, device=device) for pp in pps], pps, COS_GAMMA_BIDIR)
            psel["sae"] = {"gamma": g_sa, "proxy_H": h_sa}

        # GenFree real-only linear classifiers on proxy splits
        gf_pl, gf_pc, gf_pk = [], [], []
        p_seeds_gf = [7, 11, 19] if is_v1 else [7, 11]
        for pi, pp in enumerate(pps):
            clf_p = train_linear_classifiers_batched(
                pp["train_features"].float().to(device).unsqueeze(0).expand(len(p_seeds_gf), -1, -1),
                pp["train_labels"].long().to(device).unsqueeze(0).expand(len(p_seeds_gf), -1),
                pp["attributes"].size(0), seeds=p_seeds_gf, epochs=50, lr=1e-3, device=device,
            )
            for lg in eval_batched_classifier_logits(clf_p, pp["test_features"], device):
                gf_pl.append(lg); gf_pc.append(p_cos_list[pi]); gf_pk.append(pp)
        g_ga, e_ga, h_ga, _ = select_best_gamma_eta_fused(gf_pl, gf_pc, gf_pk, UNIFIED_FUSED_GAMMA, UNIFIED_FUSED_ETA, cls_seen_only_mode=False)
        g_gs, e_gs, h_gs, _ = select_best_gamma_eta_fused(gf_pl, gf_pc, gf_pk, GENFREE_SEENONLY_GAMMA, UNIFIED_FUSED_ETA, cls_seen_only_mode=True)
        psel["genfree_allclass"] = {"gamma": g_ga, "eta": e_ga, "proxy_H": h_ga}
        psel["genfree_seenonly"] = {"gamma": g_gs, "eta": e_gs, "proxy_H": h_gs}

        # PCF-orig & PCF-centered
        for mtag, out_key in [("pcf_orig", "pcf_spcgan"), ("pcf_cent", "pcf_spcgan_centered")]:
            entries = proxy_logits_by[(sn, mtag)]
            pl = [e[1] for e in entries]
            pc = [p_cos_list[e[0]] for e in entries]
            pp_l = [pps[e[0]] for e in entries]
            g_b, e_b, h_b, _ = select_best_gamma_eta_fused(pl, pc, pp_l, UNIFIED_FUSED_GAMMA, UNIFIED_FUSED_ETA)
            psel[out_key] = {"gamma": g_b, "eta": e_b, "proxy_H": h_b}
            if is_v1 and mtag == "pcf_orig" and bb_key == "clip_vitb16":
                v1_proxy_cache = {"p_cls_logits": pl, "p_proto_cos": pc, "p_packs": pp_l}

        if run_bl:
            for mtag in ["fclswgan", "cadavae", "tfvaegan"]:
                entries = proxy_logits_by[(sn, mtag)]
                pl = [e[1] for e in entries]
                pc = [p_cos_list[e[0]] for e in entries]
                pp_l = [pps[e[0]] for e in entries]
                gs, hs, _ = select_best_gamma_single(pl, pp_l, GEN_SINGLE_GAMMA_GRID)
                gf, ef, hf, _ = select_best_gamma_eta_fused(pl, pc, pp_l, UNIFIED_FUSED_GAMMA, UNIFIED_FUSED_ETA)
                psel[mtag] = {"gamma_single": gs, "proxy_H_single": hs, "gamma_fused": gf, "eta_fused": ef, "proxy_H_fused": hf}

        proxy_selected_map[sn] = psel
    print(f"        Done proxy selection in {time.time()-t0:.1f}s!", flush=True)

    # 2. Queue ALL Target-Split 100-epoch jobs across ALL splits into ONE super-batch!
    t_spc_jobs, t_spc_meta = [], []
    t_tf_jobs, t_tf_meta = [], []
    t_ca_jobs, t_ca_meta = [], []

    for spec in specs:
        sn = spec["name"]
        pk = packs[sn]
        is_v1 = spec["kind"] == "v1_lex"
        run_bl = (bb_key == "clip_vitb16") or is_v1
        e_seeds = SEEDS_10 if is_v1 else SEEDS_5

        for idx_s, seed in enumerate(e_seeds):
            # Return synthetic features ONLY for seed 0 of v1_lex CLIP (needed for Exp 7 t-SNE overlay!)
            want_syn = (is_v1 and bb_key == "clip_vitb16" and idx_s == 0)
            for mtag, lsp_v, a_val, b_val in [
                ("pcf_orig", "orig", 1.0, 0.1),
                ("pcf_cent", "centered", 1.0, 0.1),
            ]:
                t_spc_jobs.append({
                    "train_features": pk["train_features"], "train_labels": pk["train_labels"],
                    "attributes": pk["attributes"], "seen_classes": pk["seen_classes"],
                    "unseen_classes": pk["unseen_classes"], "test_features": pk["test_features"],
                    "seed": seed, "alpha": a_val, "beta": b_val, "lsp_variant": lsp_v,
                    "return_synthetic": (want_syn and mtag == "pcf_orig"),
                })
                t_spc_meta.append((sn, mtag, seed))
            if run_bl:
                t_spc_jobs.append({
                    "train_features": pk["train_features"], "train_labels": pk["train_labels"],
                    "attributes": pk["attributes"], "seen_classes": pk["seen_classes"],
                    "unseen_classes": pk["unseen_classes"], "test_features": pk["test_features"],
                    "seed": seed, "alpha": 0.0, "beta": 0.0, "lsp_variant": "none",
                })
                t_spc_meta.append((sn, "fclswgan", seed))

                base_t = {
                    "train_features": pk["train_features"], "train_labels": pk["train_labels"],
                    "attributes": pk["attributes"], "seen_classes": pk["seen_classes"],
                    "unseen_classes": pk["unseen_classes"], "test_features": pk["test_features"],
                    "seed": seed,
                }
                t_tf_jobs.append(base_t); t_tf_meta.append((sn, "tfvaegan", seed))
                t_ca_jobs.append(base_t); t_ca_meta.append((sn, "cadavae", seed))

    t0 = time.time()
    print(f"  [4/6] Running {len(t_spc_jobs)} Target SPCGAN/f-CLSWGAN jobs ({target_epochs}ep super-batched)...", flush=True)
    t_spc_res = run_spcgan_superbatch(t_spc_jobs, epochs=target_epochs, device=device, chunk_size=36)
    print(f"        Done in {time.time()-t0:.1f}s!", flush=True)

    t0 = time.time()
    print(f"  [5/6] Running {len(t_tf_jobs)} Target TF-VAEGAN & {len(t_ca_jobs)} Target CADA-VAE jobs ({target_epochs}ep)...", flush=True)
    t_tf_res = run_tf_vaegan_superbatch(t_tf_jobs, epochs=target_epochs, device=device, chunk_size=30) if t_tf_jobs else []
    t_ca_res = run_cada_vae_superbatch(t_ca_jobs, epochs=target_epochs, device=device, chunk_size=40) if t_ca_jobs else []
    print(f"        Done in {time.time()-t0:.1f}s!", flush=True)

    target_res_by = {}
    for meta, res in list(zip(t_spc_meta, t_spc_res)) + list(zip(t_tf_meta, t_tf_res)) + list(zip(t_ca_meta, t_ca_res)):
        sn, mtag, seed = meta
        target_res_by.setdefault((sn, mtag), []).append((seed, res))

    # 3. Evaluate ALL splits & save per-split JSONs (+ run Exp 3, Exp 4, Exp 7 on CLIP v1_lex!)
    print(f"  [6/6] Evaluating all splits and writing Exp 1 (+ Exp 3/4/7 on CLIP v1_lex)...", flush=True)
    for spec in specs:
        sn = spec["name"]
        sg = spec["group"]
        pk = packs[sn]
        psel = proxy_selected_map[sn]
        is_v1 = spec["kind"] == "v1_lex"
        run_bl = (bb_key == "clip_vitb16") or is_v1
        e_seeds = SEEDS_10 if is_v1 else SEEDS_5
        p_cos_off = get_clip_cos_logits(pk["test_features"], pk["attributes"], device)

        rows, curves = [], {}

        # VLM baselines
        r, c = eval_single_rec("VLM cosine", bb_name, ds, sn, sg, 0, "No", 0.0, p_cos_off, pk, save_curve=is_v1)
        rows.append(r)
        if c: curves["VLM cosine"] = c
        r, _ = eval_single_rec("VLM calibrated (g>=0)", bb_name, ds, sn, sg, 0, "Proxy", psel["clip_nonneg"]["gamma"], p_cos_off, pk)
        rows.append(r)
        r, _ = eval_single_rec("VLM calibrated (bidir)", bb_name, ds, sn, sg, 0, "Proxy", psel["clip_bidir"]["gamma"], p_cos_off, pk)
        rows.append(r)

        if run_bl:
            ez_l = get_eszsl_logits(pk, device=device)
            r, c = eval_single_rec("ESZSL (uncalib)", bb_name, ds, sn, sg, 0, "No", 0.0, ez_l, pk, save_curve=is_v1)
            rows.append(r)
            if c: curves["ESZSL"] = c
            r, _ = eval_single_rec("ESZSL (calibrated)", bb_name, ds, sn, sg, 0, "Proxy", psel["eszsl"]["gamma"], ez_l, pk)
            rows.append(r)

            sa_l = get_sae_logits(pk, device=device)
            r, c = eval_single_rec("SAE (uncalib)", bb_name, ds, sn, sg, 0, "No", 0.0, sa_l, pk, save_curve=is_v1)
            rows.append(r)
            if c: curves["SAE"] = c
            r, _ = eval_single_rec("SAE (calibrated)", bb_name, ds, sn, sg, 0, "Proxy", psel["sae"]["gamma"], sa_l, pk)
            rows.append(r)

        # GenFree real-only linear classifiers
        clf_gf = train_linear_classifiers_batched(
            pk["train_features"].float().to(device).unsqueeze(0).expand(len(e_seeds), -1, -1),
            pk["train_labels"].long().to(device).unsqueeze(0).expand(len(e_seeds), -1),
            pk["attributes"].size(0), seeds=e_seeds, epochs=50, lr=1e-3, device=device,
        )
        gf_logits = eval_batched_classifier_logits(clf_gf, pk["test_features"], device)
        g_ga, e_ga = psel["genfree_allclass"]["gamma"], psel["genfree_allclass"]["eta"]
        g_gs, e_gs = psel["genfree_seenonly"]["gamma"], psel["genfree_seenonly"]["eta"]
        g_pcf, e_pcf = psel["pcf_spcgan"]["gamma"], psel["pcf_spcgan"]["eta"]
        g_pcfc, e_pcfc = psel["pcf_spcgan_centered"]["gamma"], psel["pcf_spcgan_centered"]["eta"]

        for idx_s, (seed, rl) in enumerate(zip(e_seeds, gf_logits)):
            r, c = eval_fused_rec("GenFree Linear(all)+Calib+Fusion", bb_name, ds, sn, sg, seed, "Proxy", g_ga, e_ga, rl, p_cos_off, pk, seen_only=False, save_curve=(is_v1 and idx_s == 0))
            rows.append(r)
            if c: curves["GenFree Linear(all)+Fusion"] = c
            r, c = eval_fused_rec("GenFree Linear(seen)+Calib+Fusion", bb_name, ds, sn, sg, seed, "Proxy", g_gs, e_gs, rl, p_cos_off, pk, seen_only=True, save_curve=(is_v1 and idx_s == 0))
            rows.append(r)
            if c: curves["GenFree Linear(seen)+Fusion"] = c
            r, _ = eval_fused_rec("GenFree Linear(all)+Matched(g,e)", bb_name, ds, sn, sg, seed, "Matched", g_pcf, e_pcf, rl, p_cos_off, pk, seen_only=False)
            rows.append(r)

        # PCF-orig & PCF-centered
        pcf_orig_logits = []
        pcf_cent_logits = []
        for idx_s, (seed, res) in enumerate(target_res_by[(sn, "pcf_orig")]):
            cl = res["test_logits"].to(device)
            pcf_orig_logits.append((seed, cl, res))
            r, c = eval_fused_rec("PCF-SPCGAN (orig)", bb_name, ds, sn, sg, seed, "Proxy", g_pcf, e_pcf, cl, p_cos_off, pk, save_curve=(is_v1 and idx_s == 0))
            rows.append(r)
            if c: curves["PCF-SPCGAN (orig)"] = c

        for idx_s, (seed, res) in enumerate(target_res_by[(sn, "pcf_cent")]):
            cl = res["test_logits"].to(device)
            pcf_cent_logits.append((seed, cl))
            r, c = eval_fused_rec("PCF-SPCGAN (centered L_sp)", bb_name, ds, sn, sg, seed, "Proxy", g_pcfc, e_pcfc, cl, p_cos_off, pk, save_curve=(is_v1 and idx_s == 0))
            rows.append(r)
            if c: curves["PCF-SPCGAN (centered)"] = c

        if run_bl:
            for label, mtag in [("f-CLSWGAN-style", "fclswgan"), ("CADA-VAE-style", "cadavae"), ("TF-VAEGAN-style", "tfvaegan")]:
                gs = psel[mtag]["gamma_single"]
                gf = psel[mtag]["gamma_fused"]
                ef = psel[mtag]["eta_fused"]
                for idx_s, (seed, res) in enumerate(target_res_by[(sn, mtag)]):
                    cl = res["test_logits"].to(device)
                    r, c = eval_single_rec(f"{label} (uncalib)", bb_name, ds, sn, sg, seed, "No", 0.0, cl, pk, save_curve=(is_v1 and idx_s == 0))
                    rows.append(r)
                    if c: curves[label] = c
                    r, _ = eval_single_rec(f"{label} (calibrated)", bb_name, ds, sn, sg, seed, "Proxy", gs, cl, pk)
                    rows.append(r)
                    r, cf = eval_fused_rec(f"{label} + Calib + Fusion", bb_name, ds, sn, sg, seed, "Proxy", gf, ef, cl, p_cos_off, pk, save_curve=(is_v1 and idx_s == 0))
                    rows.append(r)
                    if cf: curves[f"{label}+Fusion"] = cf

        tag = f"{safe_ds}_{bb_key}_{sn}"
        (exp1_dir / f"{tag}.json").write_text(
            json.dumps({"rows": rows, "proxy_selected": psel, "curves": curves}, indent=2),
            encoding="utf-8",
        )
        # Print quick summary for this split
        pcf_hs = [r["H"] for r in rows if r["method"] == "PCF-SPCGAN (orig)"]
        pcfc_hs = [r["H"] for r in rows if r["method"] == "PCF-SPCGAN (centered L_sp)"]
        gf_hs = [r["H"] for r in rows if r["method"] == "GenFree Linear(seen)+Calib+Fusion"]
        vlm_h = [r["H"] for r in rows if r["method"] == "VLM calibrated (g>=0)"][0]
        print(
            f"    {sn:16s} | VLM_cal={vlm_h:5.2f} | GenFree(seen)={np.mean(gf_hs):5.2f} | "
            f"PCF(orig)={np.mean(pcf_hs):5.2f}+/-{np.std(pcf_hs, ddof=1):4.2f} (g={g_pcf},e={e_pcf}) | "
            f"PCF(cent)={np.mean(pcfc_hs):5.2f}+/-{np.std(pcfc_hs, ddof=1):4.2f}",
            flush=True,
        )

        # ---- REUSE EXACT v1_lex CLIP MODELS FOR EXP 3, EXP 4, AND EXP 7! ----
        if is_v1 and bb_key == "clip_vitb16":
            run_reused_exp3(ds, pk, psel, p_cos_off, gf_logits, [x[1] for x in pcf_orig_logits], [x[1] for x in pcf_cent_logits], out_root)
            run_reused_exp4(ds, pk, p_cos_off, v1_proxy_cache, [x[1] for x in pcf_orig_logits], out_root)
            run_reused_exp7(ds, pk, g_pcf, e_pcf, p_cos_off, pcf_orig_logits, out_root)

    done_marker.write_text("done\n", encoding="utf-8")
    merge_exp1(exp1_dir)
    print(f"Finished Phase 1 ({ds} | {bb_name}) in {(time.time()-t_phase)/60.0:.1f} min!", flush=True)


def merge_exp1(exp1_dir: Path):
    all_rows, all_proxy, all_curves = [], {}, {}
    for p in sorted(exp1_dir.glob("*.json")):
        if p.name.startswith("exp1_"):
            continue
        d = json.loads(p.read_text(encoding="utf-8"))
        all_rows.extend(d["rows"])
        all_proxy[p.stem] = d["proxy_selected"]
        if d.get("curves"):
            all_curves[p.stem] = d["curves"]
    if all_rows:
        with (exp1_dir / "exp1_all_raw.csv").open("w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(all_rows[0].keys()))
            w.writeheader()
            w.writerows(all_rows)
    (exp1_dir / "exp1_proxy_selected.json").write_text(json.dumps(all_proxy, indent=2), encoding="utf-8")
    (exp1_dir / "exp1_su_curves.json").write_text(json.dumps(all_curves), encoding="utf-8")


# -----------------------------------------------------------------------------
# Reused Exp 3 (10-Seed Key-Module Ablation with Informative References)
# -----------------------------------------------------------------------------
def run_reused_exp3(ds, pack, psel, proto_cos, rl_list, gl_list, glc_list, out_root: Path):
    out_dir = out_root / "exp3"
    out_dir.mkdir(parents=True, exist_ok=True)
    rep_path = out_dir / "exp3_full_report.json"
    report = json.loads(rep_path.read_text(encoding="utf-8")) if rep_path.exists() else {}

    g_pcf, e_pcf = psel["pcf_spcgan"]["gamma"], psel["pcf_spcgan"]["eta"]
    g_pcfc, e_pcfc = psel["pcf_spcgan_centered"]["gamma"], psel["pcf_spcgan_centered"]["eta"]
    g_ga, e_ga = psel["genfree_allclass"]["gamma"], psel["genfree_allclass"]["eta"]
    g_gs, e_gs = psel["genfree_seenonly"]["gamma"], psel["genfree_seenonly"]["eta"]
    g_clip = psel["clip_nonneg"]["gamma"]

    s_clip, u_clip, h_clip = eval_single_logit_with_gamma(proto_cos, pack["test_labels"], pack["seen_classes"], pack["unseen_classes"], g_clip)
    aus_clip, _ = exact_ausuc_from_logits(proto_cos, pack["test_labels"], pack["seen_classes"], pack["unseen_classes"])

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
        ds_rows.append({"dataset": ds, "seed": seed, "variant": "Calibrated CLIP (gen-free)", "mode": "Eval (gen-free)", "S": s_clip, "U": u_clip, "H": h_clip, "AUSUC": aus_clip})
        for vn, gu, eu, so in [
            ("GenFree Linear(all)+Matched", g_pcf, e_pcf, False),
            ("GenFree Linear(all)+Proxy", g_ga, e_ga, False),
            ("GenFree Linear(seen)+Proxy", g_gs, e_gs, True),
        ]:
            pr = fused_probs_from_logits(rl, proto_cos, pack["seen_classes"], gu, gu, eu, cls_seen_only_mode=so)
            s, u, h = macro_seen_unseen_accuracy(pr.argmax(dim=1), pack["test_labels"], pack["seen_classes"], pack["unseen_classes"])
            aus, _ = sweep_ausuc_fused(rl, proto_cos, pack["test_labels"], pack["seen_classes"], pack["unseen_classes"], eta=eu, cls_seen_only_mode=so)
            ds_rows.append({"dataset": ds, "seed": seed, "variant": vn, "mode": "Train+Eval (gen-free)", "S": s, "U": u, "H": h, "AUSUC": aus})

        aus_gl, _ = exact_ausuc_from_logits(gl, pack["test_labels"], pack["seen_classes"], pack["unseen_classes"])
        for vn, md, gu, eu in [
            ("Full-train (no calib/fusion)", "Train", 0.0, 0.0),
            ("+Calib only", "Eval", g_pcf, 0.0),
            ("+Fusion only", "Eval", 0.0, e_pcf),
            ("+Calib+Fusion (PCF-SPCGAN)", "Eval", g_pcf, e_pcf),
        ]:
            pr = fused_probs_from_logits(gl, proto_cos, pack["seen_classes"], gu, gu, eu)
            s, u, h = macro_seen_unseen_accuracy(pr.argmax(dim=1), pack["test_labels"], pack["seen_classes"], pack["unseen_classes"])
            aus = aus_gl if eu == 0.0 else sweep_ausuc_fused(gl, proto_cos, pack["test_labels"], pack["seen_classes"], pack["unseen_classes"], eta=eu)[0]
            ds_rows.append({"dataset": ds, "seed": seed, "variant": vn, "mode": md, "S": s, "U": u, "H": h, "AUSUC": aus})

        pr = fused_probs_from_logits(glc, proto_cos, pack["seen_classes"], g_pcfc, g_pcfc, e_pcfc)
        s, u, h = macro_seen_unseen_accuracy(pr.argmax(dim=1), pack["test_labels"], pack["seen_classes"], pack["unseen_classes"])
        aus, _ = sweep_ausuc_fused(glc, proto_cos, pack["test_labels"], pack["seen_classes"], pack["unseen_classes"], eta=e_pcfc)
        ds_rows.append({"dataset": ds, "seed": seed, "variant": "+Calib+Fusion (centered L_sp)", "mode": "Train+Eval", "S": s, "U": u, "H": h, "AUSUC": aus})

    H_mat = np.array([[next(r["H"] for r in ds_rows if r["seed"] == s and r["variant"] == vn) for vn in variants_order] for s in SEEDS_10])
    A_mat = np.array([[next(r["AUSUC"] for r in ds_rows if r["seed"] == s and r["variant"] == vn) for vn in variants_order] for s in SEEDS_10])

    summary = []
    for vn in variants_order:
        sub = [r for r in ds_rows if r["variant"] == vn]
        summary.append({
            "variant": vn, "mode": sub[0]["mode"], "runs": len(sub),
            "S_mean": float(np.mean([r["S"] for r in sub])), "S_std": float(np.std([r["S"] for r in sub], ddof=1)),
            "U_mean": float(np.mean([r["U"] for r in sub])), "U_std": float(np.std([r["U"] for r in sub], ddof=1)),
            "H_mean": float(np.mean([r["H"] for r in sub])), "H_std": float(np.std([r["H"] for r in sub], ddof=1)),
            "AUSUC_mean": float(np.mean([r["AUSUC"] for r in sub])), "AUSUC_std": float(np.std([r["AUSUC"] for r in sub], ddof=1)),
        })

    report[ds] = {
        "summary": summary,
        "rm_anova_eval4": rm_anova_greenhouse_geisser(H_mat[:, 4:8]),
        "rm_anova_informative": rm_anova_greenhouse_geisser(H_mat[:, [2, 3, 7, 8]]),
        "paired_H_vs_GenFree_seen": paired_comparison_table(variants_order, H_mat, ref_idx=3),
        "paired_H_vs_GenFree_all": paired_comparison_table(variants_order, H_mat, ref_idx=2),
        "paired_H_vs_CalibCLIP": paired_comparison_table(variants_order, H_mat, ref_idx=0),
        "paired_AUSUC_vs_GenFree_seen": paired_comparison_table(variants_order, A_mat, ref_idx=3),
    }
    rep_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    safe = ds.lower().replace("-", "_")
    with (out_dir / f"exp3_{safe}_raw_10seed.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(ds_rows[0].keys()))
        w.writeheader()
        w.writerows(ds_rows)
    print(f"    -> Reused Exp 3 saved for {ds}!", flush=True)


# -----------------------------------------------------------------------------
# Reused Exp 4 (Proxy Surface, Transferability, Separate Gammas, Temp T Tuning)
# -----------------------------------------------------------------------------
def run_reused_exp4(ds, pack, t_proto_cos, v1_proxy_cache, t_cls_logits, out_root: Path):
    out_dir = out_root / "exp4"
    out_dir.mkdir(parents=True, exist_ok=True)
    rep_path = out_dir / "exp4_full_report.json"
    report = json.loads(rep_path.read_text(encoding="utf-8")) if rep_path.exists() else {}

    p_cls_logits = v1_proxy_cache["p_cls_logits"]
    p_proto_cos = v1_proxy_cache["p_proto_cos"]
    p_pks = v1_proxy_cache["p_packs"]

    surface_rows = []
    for g in UNIFIED_FUSED_GAMMA:
        for e in UNIFIED_FUSED_ETA:
            p_hs = []
            for cl, pc, pp in zip(p_cls_logits, p_proto_cos, p_pks):
                pr = fused_probs_from_logits(cl, pc, pp["seen_classes"], g, g, e, temperature=0.07, active_classes=pp["active_classes"])
                p_hs.append(macro_seen_unseen_accuracy(pr.argmax(dim=1), pp["test_labels"], pp["seen_classes"], pp["unseen_classes"])[2])
            t_ss, t_us, t_hs = [], [], []
            for cl in t_cls_logits:
                pr = fused_probs_from_logits(cl, t_proto_cos, pack["seen_classes"], g, g, e, temperature=0.07)
                s, u, h = macro_seen_unseen_accuracy(pr.argmax(dim=1), pack["test_labels"], pack["seen_classes"], pack["unseen_classes"])
                t_ss.append(s); t_us.append(u); t_hs.append(h)
            surface_rows.append({
                "gamma": g, "eta": e,
                "proxy_H_mean": float(np.mean(p_hs)), "proxy_H_std": float(np.std(p_hs, ddof=1)),
                "target_S_mean": float(np.mean(t_ss)), "target_U_mean": float(np.mean(t_us)),
                "target_H_mean": float(np.mean(t_hs)), "target_H_std": float(np.std(t_hs, ddof=1)),
            })

    p_arr = np.array([r["proxy_H_mean"] for r in surface_rows])
    t_arr = np.array([r["target_H_mean"] for r in surface_rows])
    sp_r, sp_p = stats.spearmanr(p_arr, t_arr)
    pe_r, pe_p = stats.pearsonr(p_arr, t_arr)
    best_p = max(surface_rows, key=lambda r: r["proxy_H_mean"])
    best_o = max(surface_rows, key=lambda r: r["target_H_mean"])
    regret = best_o["target_H_mean"] - best_p["target_H_mean"]

    # Decoupled (gc, gp, eta) at T=0.07
    best_dec, best_dec_h = (best_p["gamma"], best_p["gamma"], best_p["eta"]), -1.0
    for gc in DECOUPLED_G_CLS:
        for gp in DECOUPLED_G_PROTO:
            for e in DECOUPLED_ETA:
                p_hs = []
                for cl, pc, pp in zip(p_cls_logits, p_proto_cos, p_pks):
                    pr = fused_probs_from_logits(cl, pc, pp["seen_classes"], gc, gp, e, temperature=0.07, active_classes=pp["active_classes"])
                    p_hs.append(macro_seen_unseen_accuracy(pr.argmax(dim=1), pp["test_labels"], pp["seen_classes"], pp["unseen_classes"])[2])
                mh = float(np.mean(p_hs))
                if mh > best_dec_h:
                    best_dec_h = mh; best_dec = (gc, gp, e)

    gc_sel, gp_sel, e_dec_sel = best_dec
    sh_S, sh_U, sh_H, dc_S, dc_U, dc_H = [], [], [], [], [], []
    for cl in t_cls_logits:
        pr1 = fused_probs_from_logits(cl, t_proto_cos, pack["seen_classes"], best_p["gamma"], best_p["gamma"], best_p["eta"], temperature=0.07)
        s1, u1, h1 = macro_seen_unseen_accuracy(pr1.argmax(dim=1), pack["test_labels"], pack["seen_classes"], pack["unseen_classes"])
        sh_S.append(s1); sh_U.append(u1); sh_H.append(h1)

        pr2 = fused_probs_from_logits(cl, t_proto_cos, pack["seen_classes"], gc_sel, gp_sel, e_dec_sel, temperature=0.07)
        s2, u2, h2 = macro_seen_unseen_accuracy(pr2.argmax(dim=1), pack["test_labels"], pack["seen_classes"], pack["unseen_classes"])
        dc_S.append(s2); dc_U.append(u2); dc_H.append(h2)

    _, p_dec = exact_paired_permutation_test(dc_H, sh_H)
    boot_dec = bootstrap_mean_diff_ci(dc_H, sh_H)

    temp_rows = []
    for T in TEMP_GRID:
        scale = 0.07 / T
        gp_grid_T = sorted(set(round(x * scale, 4) for x in [-0.5, 0.0, 0.25, 0.5, 1.0, 1.5, 2.0, 2.5]))
        g_sh_T = sorted(set(UNIFIED_FUSED_GAMMA + [round(x * scale, 4) for x in [0.5, 1.0, 1.5, 2.0]]))
        b_sh, b_sh_h = (0.0, 0.75), -1.0
        for g in g_sh_T:
            for e in [0.4, 0.5, 0.6, 0.7, 0.75, 0.8, 0.85, 0.9]:
                mh = float(np.mean([
                    macro_seen_unseen_accuracy(
                        fused_probs_from_logits(cl, pc, pp["seen_classes"], g, g, e, temperature=T, active_classes=pp["active_classes"]).argmax(dim=1),
                        pp["test_labels"], pp["seen_classes"], pp["unseen_classes"]
                    )[2]
                    for cl, pc, pp in zip(p_cls_logits, p_proto_cos, p_pks)
                ]))
                if mh > b_sh_h:
                    b_sh_h = mh; b_sh = (g, e)

        b_dc, b_dc_h = (1.5, 1.0, 0.75), -1.0
        for gc in [0.0, 1.0, 1.5, 2.0, 2.5, 3.0, 4.0]:
            for gp in gp_grid_T:
                for e in [0.5, 0.6, 0.7, 0.75, 0.8, 0.85]:
                    mh = float(np.mean([
                        macro_seen_unseen_accuracy(
                            fused_probs_from_logits(cl, pc, pp["seen_classes"], gc, gp, e, temperature=T, active_classes=pp["active_classes"]).argmax(dim=1),
                            pp["test_labels"], pp["seen_classes"], pp["unseen_classes"]
                        )[2]
                        for cl, pc, pp in zip(p_cls_logits, p_proto_cos, p_pks)
                    ]))
                    if mh > b_dc_h:
                        b_dc_h = mh; b_dc = (gc, gp, e)

        sh_ths = [
            macro_seen_unseen_accuracy(
                fused_probs_from_logits(cl, t_proto_cos, pack["seen_classes"], b_sh[0], b_sh[0], b_sh[1], temperature=T).argmax(dim=1),
                pack["test_labels"], pack["seen_classes"], pack["unseen_classes"]
            )[2]
            for cl in t_cls_logits
        ]
        dc_ths = [
            macro_seen_unseen_accuracy(
                fused_probs_from_logits(cl, t_proto_cos, pack["seen_classes"], b_dc[0], b_dc[1], b_dc[2], temperature=T).argmax(dim=1),
                pack["test_labels"], pack["seen_classes"], pack["unseen_classes"]
            )[2]
            for cl in t_cls_logits
        ]
        temp_rows.append({
            "T": T,
            "shared_gamma": b_sh[0], "shared_eta": b_sh[1], "shared_proxy_H": b_sh_h,
            "shared_target_H_mean": float(np.mean(sh_ths)), "shared_target_H_std": float(np.std(sh_ths, ddof=1)),
            "dec_gc": b_dc[0], "dec_gp": b_dc[1], "dec_eta": b_dc[2], "dec_proxy_H": b_dc_h,
            "dec_target_H_mean": float(np.mean(dc_ths)), "dec_target_H_std": float(np.std(dc_ths, ddof=1)),
        })

    report[ds] = {
        "surface": surface_rows,
        "transferability": {
            "spearman_rho": float(sp_r), "spearman_p": float(sp_p),
            "pearson_r": float(pe_r), "pearson_p": float(pe_p),
            "proxy_selected": best_p, "oracle_best": best_o, "regret_H": float(regret),
        },
        "shared_vs_decoupled_T007": {
            "shared_gamma": best_p["gamma"], "shared_eta": best_p["eta"],
            "shared_S_mean": float(np.mean(sh_S)), "shared_U_mean": float(np.mean(sh_U)),
            "shared_H_mean": float(np.mean(sh_H)), "shared_H_std": float(np.std(sh_H, ddof=1)),
            "decoupled_gc": gc_sel, "decoupled_gp": gp_sel, "decoupled_eta": e_dec_sel, "decoupled_proxy_H": best_dec_h,
            "decoupled_S_mean": float(np.mean(dc_S)), "decoupled_U_mean": float(np.mean(dc_U)),
            "decoupled_H_mean": float(np.mean(dc_H)), "decoupled_H_std": float(np.std(dc_H, ddof=1)),
            "p_perm_exact": float(p_dec), **boot_dec,
        },
        "temperature_sweep": temp_rows,
    }
    rep_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"    -> Reused Exp 4 saved for {ds} (Spearman={sp_r:.3f}, Regret={regret:.2f} pp, Decoupled diff={boot_dec['mean_diff']:+.2f})!", flush=True)


# -----------------------------------------------------------------------------
# Reused Exp 7 (10-Seed Confusion Matrices, Per-Class Acc & t-SNE Real+Gen)
# -----------------------------------------------------------------------------
def run_reused_exp7(ds, pack, gamma, eta, proto_cos, pcf_orig_logits, out_root: Path):
    out_dir = out_root / "exp7"
    out_dir.mkdir(parents=True, exist_ok=True)
    rep_path = out_dir / "exp7_diagnostics_10seed.json"
    report = json.loads(rep_path.read_text(encoding="utf-8")) if rep_path.exists() else {}

    cnames = pack["class_names"]
    nc = len(cnames)
    seen_set = set(pack["seen_classes"])
    labels_np = pack["test_labels"].numpy()

    cm_per_seed, acc_per_seed = [], []
    tsne_bundle = None
    for idx_s, (seed, cl, res) in enumerate(pcf_orig_logits):
        pr = fused_probs_from_logits(cl, proto_cos, pack["seen_classes"], gamma, gamma, eta)
        preds_np = pr.argmax(dim=1).cpu().numpy()
        cm = np.zeros((nc, nc), dtype=np.float64)
        for y, p in zip(labels_np, preds_np):
            cm[y, p] += 1.0
        rsum = cm.sum(axis=1, keepdims=True)
        cm_norm = np.divide(cm, rsum, out=np.zeros_like(cm), where=rsum > 0) * 100.0
        cm_per_seed.append(cm_norm)
        acc_per_seed.append(np.diag(cm_norm))

        if idx_s == 0 and "fake_seen" in res:
            fs_x, fs_y = res["fake_seen"]
            fu_x, fu_y = res["fake_unseen"]
            gf_l, gy_l = [], []
            for c in pack["seen_classes"]:
                m = fs_y == c
                gf_l.append(fs_x[m][:50]); gy_l.append(fs_y[m][:50])
            for c in pack["unseen_classes"]:
                m = fu_y == c
                gf_l.append(fu_x[m][:50]); gy_l.append(fu_y[m][:50])
            tsne_bundle = {
                "dataset": ds, "seed": seed, "class_names": cnames,
                "seen_classes": pack["seen_classes"], "unseen_classes": pack["unseen_classes"],
                "real_test_features": pack["test_features"].cpu(),
                "real_test_labels": pack["test_labels"].cpu(),
                "real_test_preds": torch.tensor(preds_np, dtype=torch.long),
                "gen_features": torch.cat(gf_l, dim=0),
                "gen_labels": torch.cat(gy_l, dim=0),
            }

    cm_stack = np.stack(cm_per_seed, axis=0)
    cm_mean = cm_stack.mean(axis=0)
    cm_std = cm_stack.std(axis=0, ddof=1)
    acc_stack = np.stack(acc_per_seed, axis=0)

    per_class = [
        {"class_id": cid, "class_name": cn, "split": "seen" if cid in seen_set else "unseen",
         "acc_mean": float(acc_stack[:, cid].mean()), "acc_std": float(acc_stack[:, cid].std(ddof=1))}
        for cid, cn in enumerate(cnames)
    ]
    top_conf = []
    for i in range(nc):
        for j in range(nc):
            if i == j or cm_mean[i, j] < 1.0:
                continue
            top_conf.append({
                "true_class": cnames[i], "true_split": "seen" if i in seen_set else "unseen",
                "pred_class": cnames[j], "pred_split": "seen" if j in seen_set else "unseen",
                "rate_mean": float(cm_mean[i, j]), "rate_std": float(cm_std[i, j]),
            })
    top_conf.sort(key=lambda x: x["rate_mean"], reverse=True)

    safe = ds.lower().replace("-", "_")
    if tsne_bundle is not None:
        torch.save(tsne_bundle, out_dir / f"{safe}_tsne_real_and_gen.pt")
    np.save(out_dir / f"{safe}_cm_mean_10seed.npy", cm_mean)
    np.save(out_dir / f"{safe}_cm_std_10seed.npy", cm_std)

    report[ds] = {
        "gamma": gamma, "eta": eta, "class_names": cnames,
        "seen_classes": pack["seen_classes"], "unseen_classes": pack["unseen_classes"],
        "per_class_10seed": per_class, "top_confusions_10seed": top_conf[:30],
    }
    rep_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"    -> Reused Exp 7 saved for {ds} (top confusion: {top_conf[0]['true_class']}->{top_conf[0]['pred_class']} {top_conf[0]['rate_mean']:.1f}%)!", flush=True)


# =============================================================================
# PHASE 2: Exp 2 (8 Structural-Loss Variants x 10 Seeds + Modality Gap + Beta)
# =============================================================================
def run_phase2_exp2(ds: str, full_packs_dir: Path, out_root: Path, device: str, epochs: int = 100):
    from rev_exp2_constraint_and_lsp import measure_feature_geometry, measure_logit_bias_from_logits, measure_modality_gap

    out_dir = out_root / "exp2"
    out_dir.mkdir(parents=True, exist_ok=True)
    safe = ds.lower().replace("-", "_")
    rep_file = out_dir / f"exp2_{safe}_report.json"
    if rep_file.exists():
        print(f"[RESUME] Exp 2 ({ds}) already complete!", flush=True)
        return

    t0 = time.time()
    fn = "aid_clip_vitb16_full.pth" if ds == "AID" else "nwpu_clip_vitb16_full.pth"
    fp = torch.load(full_packs_dir / fn, map_location="cpu")
    spec = get_split_specs(ds)[0]
    pk = build_split_pack(fp, spec, prompt_key="llm_v1")

    # Pull proxy-selected (gamma, eta) from Exp 1 if present
    exp1_p = out_root / "exp1" / "exp1_proxy_selected.json"
    tag = f"{safe}_clip_vitb16_{spec['name']}"
    gamma, eta = (1.8, 0.8) if ds == "AID" else (2.0, 0.75)
    if exp1_p.exists():
        pl = json.loads(exp1_p.read_text(encoding="utf-8"))
        if tag in pl and "pcf_spcgan" in pl[tag]:
            gamma = float(pl[tag]["pcf_spcgan"]["gamma"])
            eta = float(pl[tag]["pcf_spcgan"]["eta"])

    print(f"\n=== PHASE 2 (Exp 2, 8 variants x 10 seeds super-batched): {ds} (gamma={gamma}, eta={eta}) ===", flush=True)
    mgap = measure_modality_gap(pk)
    proto_cos = get_clip_cos_logits(pk["test_features"], pk["attributes"], device)

    # Queue ALL 8 variants x 10 seeds = 80 jobs in 2 super-batches of K=40!
    jobs, meta = [], []
    for vn, lsp_v, use_c in EXP2_VARIANTS:
        for idx_s, seed in enumerate(SEEDS_10):
            jobs.append({
                "train_features": pk["train_features"], "train_labels": pk["train_labels"],
                "attributes": pk["attributes"], "seen_classes": pk["seen_classes"],
                "unseen_classes": pk["unseen_classes"], "test_features": pk["test_features"],
                "seed": seed, "alpha": 1.0 if lsp_v != "none" else 0.0,
                "beta": 0.1 if use_c else 0.0, "lsp_variant": lsp_v,
                "return_synthetic": (idx_s < 5),
            })
            meta.append((vn, seed, idx_s))

    res_list = run_spcgan_superbatch(jobs, epochs=epochs, device=device, chunk_size=40)

    ds_rows = []
    geom_u = {v[0]: [] for v in EXP2_VARIANTS}
    geom_s = {v[0]: [] for v in EXP2_VARIANTS}
    bias_m = {v[0]: [] for v in EXP2_VARIANTS}
    for (vn, seed, idx_s), res in zip(meta, res_list):
        cl = res["test_logits"].to(device)
        pr = fused_probs_from_logits(cl, proto_cos, pk["seen_classes"], gamma, gamma, eta)
        s, u, h = macro_seen_unseen_accuracy(pr.argmax(dim=1), pk["test_labels"], pk["seen_classes"], pk["unseen_classes"])
        zu = compute_zsl_unseen_only(pr, pk["test_labels"], pk["unseen_classes"])
        aus, _ = sweep_ausuc_fused(cl, proto_cos, pk["test_labels"], pk["seen_classes"], pk["unseen_classes"], eta=eta)
        ds_rows.append({
            "dataset": ds, "seed": seed, "variant": vn, "gamma": gamma, "eta": eta,
            "S": round(s, 4), "U": round(u, 4), "H": round(h, 4), "AUSUC": round(aus, 4), "ZSL_U": round(zu, 4),
        })
        if idx_s < 5:
            fs_x, fs_y = res["fake_seen"]
            fu_x, fu_y = res["fake_unseen"]
            geom_u[vn].append(measure_feature_geometry(pk["test_features"], pk["test_labels"], fu_x, fu_y, pk["unseen_classes"]))
            geom_s[vn].append(measure_feature_geometry(pk["test_features"], pk["test_labels"], fs_x, fs_y, pk["seen_classes"]))
            bias_m[vn].append(measure_logit_bias_from_logits(cl, res["cls_weight"], pk["test_labels"], pk["seen_classes"], pk["unseen_classes"]))

    # Beta proxy-vs-official diagnostic (6 betas x 3 proxy x 2 seeds = 36 proxy @ 50ep; 6 x 5 = 30 target @ 100ep)
    betas = [0.0, 0.05, 0.1, 0.2, 0.5, 1.0]
    pps = [make_seen_only_proxy_pack(pk, 0.2, ps, 0.2) for ps in PROXY_SPLIT_SEEDS]
    bp_jobs, bp_meta = [], []
    for b in betas:
        for pi, pp in enumerate(pps):
            for ts in [7, 11]:
                bp_jobs.append({
                    "train_features": pp["train_features"], "train_labels": pp["train_labels"],
                    "attributes": pp["attributes"], "seen_classes": pp["seen_classes"],
                    "unseen_classes": pp["unseen_classes"], "test_features": pp["test_features"],
                    "seed": ts, "alpha": 1.0, "beta": b, "lsp_variant": "orig",
                })
                bp_meta.append((b, pi))
    bp_res = run_spcgan_superbatch(bp_jobs, epochs=50, device=device, chunk_size=36)

    bt_jobs, bt_meta = [], []
    for b in betas:
        for ts in SEEDS_5:
            bt_jobs.append({
                "train_features": pk["train_features"], "train_labels": pk["train_labels"],
                "attributes": pk["attributes"], "seen_classes": pk["seen_classes"],
                "unseen_classes": pk["unseen_classes"], "test_features": pk["test_features"],
                "seed": ts, "alpha": 1.0, "beta": b, "lsp_variant": "orig",
            })
            bt_meta.append(b)
    bt_res = run_spcgan_superbatch(bt_jobs, epochs=epochs, device=device, chunk_size=30)

    pp_cos = [get_clip_cos_logits(pp["test_features"], pp["attributes"], device) for pp in pps]
    beta_diag = []
    for b in betas:
        phs = []
        for (bm, pi), r in zip(bp_meta, bp_res):
            if bm == b:
                pp = pps[pi]
                pr = fused_probs_from_logits(r["test_logits"].to(device), pp_cos[pi], pp["seen_classes"], gamma, gamma, eta, active_classes=pp["active_classes"])
                phs.append(macro_seen_unseen_accuracy(pr.argmax(dim=1), pp["test_labels"], pp["seen_classes"], pp["unseen_classes"])[2])
        oss, ous, ohs = [], [], []
        for bm, r in zip(bt_meta, bt_res):
            if bm == b:
                pr = fused_probs_from_logits(r["test_logits"].to(device), proto_cos, pk["seen_classes"], gamma, gamma, eta)
                s, u, h = macro_seen_unseen_accuracy(pr.argmax(dim=1), pk["test_labels"], pk["seen_classes"], pk["unseen_classes"])
                oss.append(s); ous.append(u); ohs.append(h)
        beta_diag.append({
            "beta": b,
            "proxy_H_mean": float(np.mean(phs)), "proxy_H_std": float(np.std(phs, ddof=1)),
            "official_S_mean": float(np.mean(oss)), "official_U_mean": float(np.mean(ous)),
            "official_H_mean": float(np.mean(ohs)), "official_H_std": float(np.std(ohs, ddof=1)),
        })

    vnames = [v[0] for v in EXP2_VARIANTS]
    H_mat = np.array([[next(r["H"] for r in ds_rows if r["seed"] == s and r["variant"] == vn) for vn in vnames] for s in SEEDS_10])
    A_mat = np.array([[next(r["AUSUC"] for r in ds_rows if r["seed"] == s and r["variant"] == vn) for vn in vnames] for s in SEEDS_10])

    summary_rows, geom_summary = [], {}
    for vn in vnames:
        sub = [r for r in ds_rows if r["variant"] == vn]
        summary_rows.append({
            "variant": vn,
            "S_mean": float(np.mean([r["S"] for r in sub])), "S_std": float(np.std([r["S"] for r in sub], ddof=1)),
            "U_mean": float(np.mean([r["U"] for r in sub])), "U_std": float(np.std([r["U"] for r in sub], ddof=1)),
            "H_mean": float(np.mean([r["H"] for r in sub])), "H_std": float(np.std([r["H"] for r in sub], ddof=1)),
            "AUSUC_mean": float(np.mean([r["AUSUC"] for r in sub])), "AUSUC_std": float(np.std([r["AUSUC"] for r in sub], ddof=1)),
        })
        geom_summary[vn] = {
            "unseen": {k: float(np.mean([x[k] for x in geom_u[vn]])) for k in geom_u[vn][0]},
            "seen": {k: float(np.mean([x[k] for x in geom_s[vn]])) for k in geom_s[vn][0]},
            "logit_bias": {k: float(np.mean([x[k] for x in bias_m[vn]])) for k in bias_m[vn][0]},
        }
        sr = summary_rows[-1]; gu = geom_summary[vn]["unseen"]
        print(
            f"  {vn:24s} | H={sr['H_mean']:5.2f}+/-{sr['H_std']:4.2f} | AUSUC={sr['AUSUC_mean']:5.2f} | "
            f"intra={gu['fake_intra_cos']:.3f} (real={gu['real_intra_cos']:.3f}) | cent={gu['centroid_cos_to_real']:.3f}",
            flush=True,
        )

    rep = {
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
    with (out_dir / f"exp2_{safe}_raw_10seed.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(ds_rows[0].keys()))
        w.writeheader()
        w.writerows(ds_rows)
    rep_file.write_text(json.dumps(rep, indent=2), encoding="utf-8")
    print(f"Finished Phase 2 Exp 2 ({ds}) in {(time.time()-t0)/60.0:.1f} min!", flush=True)


# =============================================================================
# PHASE 3A: Exp 5 (Hyperparameter Sensitivity & Runtime Profiling)
# =============================================================================
def run_phase3_exp5(full_packs_dir: Path, out_root: Path, device: str, epochs: int = 100):
    out_dir = out_root / "exp5"
    out_dir.mkdir(parents=True, exist_ok=True)
    rep_file = out_dir / "exp5_sensitivity_report.json"
    if rep_file.exists():
        print("[RESUME] Exp 5 already complete!", flush=True)
        return

    t_all = time.time()
    exp1_p = out_root / "exp1" / "exp1_proxy_selected.json"
    pl = json.loads(exp1_p.read_text(encoding="utf-8")) if exp1_p.exists() else {}
    report = {
        "device_name": torch.cuda.get_device_name(0) if device == "cuda" else "cpu",
        "torch_version": torch.__version__, "cuda_version": torch.version.cuda, "datasets": {},
    }

    for ds, fn, def_g, def_e in [("AID", "aid_clip_vitb16_full.pth", 1.8, 0.8), ("NWPU-RESISC45", "nwpu_clip_vitb16_full.pth", 2.0, 0.75)]:
        fp = torch.load(full_packs_dir / fn, map_location="cpu")
        spec = get_split_specs(ds)[0]
        pk = build_split_pack(fp, spec, prompt_key="llm_v1")
        safe = ds.lower().replace("-", "_")
        tag = f"{safe}_clip_vitb16_{spec['name']}"
        gamma = float(pl.get(tag, {}).get("pcf_spcgan", {}).get("gamma", def_g))
        eta = float(pl.get(tag, {}).get("pcf_spcgan", {}).get("eta", def_e))
        p_cos = get_clip_cos_logits(pk["test_features"], pk["attributes"], device)

        print(f"\n=== PHASE 3A (Exp 5 Sensitivity): {ds} (gamma={gamma}, eta={eta}) ===", flush=True)

        # Single-seed exact timing
        if device == "cuda": torch.cuda.synchronize()
        ts0 = time.time()
        r1 = run_spcgan_superbatch([{
            "train_features": pk["train_features"], "train_labels": pk["train_labels"],
            "attributes": pk["attributes"], "seen_classes": pk["seen_classes"],
            "unseen_classes": pk["unseen_classes"], "test_features": pk["test_features"],
            "seed": 7, "alpha": 1.0, "beta": 0.1, "lsp_variant": "orig",
        }], epochs=epochs, device=device, chunk_size=1)[0]
        if device == "cuda": torch.cuda.synchronize()
        single_sec = time.time() - ts0
        ti0 = time.time()
        _ = fused_probs_from_logits(r1["test_logits"].to(device), p_cos, pk["seen_classes"], gamma, gamma, eta).argmax(dim=1)
        if device == "cuda": torch.cuda.synchronize()
        infer_ms = (time.time() - ti0) * 1000.0

        # 1. Pseudo-feature ratio: train 5 generators ONCE (return_generator=True), re-sample & refit linear classifier for all 8 (N_s, N_u) pairs!
        base_gen_jobs = [{
            "train_features": pk["train_features"], "train_labels": pk["train_labels"],
            "attributes": pk["attributes"], "seen_classes": pk["seen_classes"],
            "unseen_classes": pk["unseen_classes"], "test_features": pk["test_features"],
            "seed": seed, "alpha": 1.0, "beta": 0.1, "lsp_variant": "orig", "return_generator": True,
        } for seed in SEEDS_5]
        gen_res = run_spcgan_superbatch(base_gen_jobs, epochs=epochs, device=device, chunk_size=5)

        ratio_results = []
        attrs_gpu = pk["attributes"].float().to(device)
        rx_gpu = pk["train_features"].float().to(device)
        ry_gpu = pk["train_labels"].long().to(device)
        tx_gpu = pk["test_features"].float().to(device)
        nc = attrs_gpu.size(0)
        for ns, nu in [(0, 500), (0, 1000), (50, 200), (50, 500), (50, 1000), (50, 2000), (200, 1000), (500, 1000)]:
            all_x_list, all_y_list = [], []
            with torch.no_grad():
                for k, seed in enumerate(SEEDS_5):
                    torch.manual_seed(seed * 997 + ns * 13 + nu)
                    st = gen_res[k]["gen_state"]
                    w1, b1 = st["w1"].to(device), st["b1"].to(device)
                    w2, b2 = st["w2"].to(device), st["b2"].to(device)
                    w3, b3 = st["w3"].to(device), st["b3"].to(device)
                    parts_x, parts_y = [rx_gpu], [ry_gpu]
                    for clist, nper in [(pk["seen_classes"], ns), (pk["unseen_classes"], nu)]:
                        if nper > 0:
                            cids = torch.tensor(list(clist), device=device, dtype=torch.long).repeat_interleave(nper)
                            h = torch.cat([torch.randn(cids.size(0), 15, device=device), attrs_gpu[cids]], dim=1)
                            h = F.leaky_relu(h @ w1 + b1, 0.2, inplace=True)
                            h = F.leaky_relu(h @ w2 + b2, 0.2, inplace=True)
                            parts_x.append(F.normalize(h @ w3 + b3, p=2, dim=1))
                            parts_y.append(cids)
                    all_x_list.append(torch.cat(parts_x, dim=0))
                    all_y_list.append(torch.cat(parts_y, dim=0))
            clf_b = train_linear_classifiers_batched(
                torch.stack(all_x_list, dim=0), torch.stack(all_y_list, dim=0),
                nc, seeds=SEEDS_5, epochs=50, lr=1e-3, device=device,
            )
            ss, us, hs, aus_l = [], [], [], []
            for cl in eval_batched_classifier_logits(clf_b, tx_gpu, device):
                pr = fused_probs_from_logits(cl, p_cos, pk["seen_classes"], gamma, gamma, eta)
                s, u, h = macro_seen_unseen_accuracy(pr.argmax(dim=1), pk["test_labels"], pk["seen_classes"], pk["unseen_classes"])
                aus, _ = sweep_ausuc_fused(cl, p_cos, pk["test_labels"], pk["seen_classes"], pk["unseen_classes"], eta=eta)
                ss.append(s); us.append(u); hs.append(h); aus_l.append(aus)
            ratio_results.append({
                "fake_seen": ns, "fake_unseen": nu,
                "S_mean": float(np.mean(ss)), "S_std": float(np.std(ss, ddof=1)),
                "U_mean": float(np.mean(us)), "U_std": float(np.std(us, ddof=1)),
                "H_mean": float(np.mean(hs)), "H_std": float(np.std(hs, ddof=1)),
                "AUSUC_mean": float(np.mean(aus_l)), "AUSUC_std": float(np.std(aus_l, ddof=1)),
            })
            print(f"  N_syn=({ns:3d},{nu:4d}) | H={np.mean(hs):5.2f}+/-{np.std(hs, ddof=1):4.2f} | AUSUC={np.mean(aus_l):5.2f}", flush=True)

        # 2. Alpha (6 values) + Tau (5 values) = 11 configs x 5 seeds = 55 jobs in 2 super-batches!
        hp_jobs, hp_meta = [], []
        for alpha in [0.0, 0.1, 0.5, 1.0, 2.0, 5.0]:
            for seed in SEEDS_5:
                hp_jobs.append({
                    "train_features": pk["train_features"], "train_labels": pk["train_labels"],
                    "attributes": pk["attributes"], "seen_classes": pk["seen_classes"],
                    "unseen_classes": pk["unseen_classes"], "test_features": pk["test_features"],
                    "seed": seed, "alpha": alpha, "beta": 0.1, "tau_con": 0.1,
                    "lsp_variant": "orig" if alpha > 0 else "none",
                })
                hp_meta.append(("alpha", alpha))
        for tau in [0.05, 0.07, 0.1, 0.2, 0.5]:
            for seed in SEEDS_5:
                hp_jobs.append({
                    "train_features": pk["train_features"], "train_labels": pk["train_labels"],
                    "attributes": pk["attributes"], "seen_classes": pk["seen_classes"],
                    "unseen_classes": pk["unseen_classes"], "test_features": pk["test_features"],
                    "seed": seed, "alpha": 1.0, "beta": 0.1, "tau_con": tau, "lsp_variant": "orig",
                })
                hp_meta.append(("tau", tau))

        hp_res = run_spcgan_superbatch(hp_jobs, epochs=epochs, device=device, chunk_size=30)

        def collect_hp(kind_key, vals_list, field_name):
            out = []
            for val in vals_list:
                ss, us, hs, aus_l = [], [], [], []
                for (knd, v), r in zip(hp_meta, hp_res):
                    if knd == kind_key and v == val:
                        cl = r["test_logits"].to(device)
                        pr = fused_probs_from_logits(cl, p_cos, pk["seen_classes"], gamma, gamma, eta)
                        s, u, h = macro_seen_unseen_accuracy(pr.argmax(dim=1), pk["test_labels"], pk["seen_classes"], pk["unseen_classes"])
                        aus, _ = sweep_ausuc_fused(cl, p_cos, pk["test_labels"], pk["seen_classes"], pk["unseen_classes"], eta=eta)
                        ss.append(s); us.append(u); hs.append(h); aus_l.append(aus)
                out.append({
                    field_name: val,
                    "S_mean": float(np.mean(ss)), "S_std": float(np.std(ss, ddof=1)),
                    "U_mean": float(np.mean(us)), "U_std": float(np.std(us, ddof=1)),
                    "H_mean": float(np.mean(hs)), "H_std": float(np.std(hs, ddof=1)),
                    "AUSUC_mean": float(np.mean(aus_l)), "AUSUC_std": float(np.std(aus_l, ddof=1)),
                })
            return out

        report["datasets"][ds] = {
            "gamma": gamma, "eta": eta,
            "single_run_train_sec": round(single_sec, 3),
            "inference_ms": round(infer_ms, 3),
            "pseudo_feature_ratio": ratio_results,
            "alpha_sensitivity": collect_hp("alpha", [0.0, 0.1, 0.5, 1.0, 2.0, 5.0], "alpha"),
            "tau_sensitivity": collect_hp("tau", [0.05, 0.07, 0.1, 0.2, 0.5], "tau_con"),
        }

    rep_file.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Finished Phase 3A (Exp 5) in {(time.time()-t_all)/60.0:.1f} min!", flush=True)


# =============================================================================
# PHASE 3B: Exp 6 (4-Prompt Sensitivity on AID & NWPU, CLIP & RemoteCLIP)
# =============================================================================
def run_phase3_exp6(full_packs_dir: Path, out_root: Path, device: str, proxy_epochs: int = 50, target_epochs: int = 100):
    out_dir = out_root / "exp6"
    out_dir.mkdir(parents=True, exist_ok=True)
    rep_file = out_dir / "exp6_prompt_report.json"
    report = json.loads(rep_file.read_text(encoding="utf-8")) if rep_file.exists() else {}

    t_all = time.time()
    PROMPT_KEYS = ["plain_template", "generic_ensemble", "llm_v1", "llm_v2"]
    cs = 16 if (device == "cuda" and torch.cuda.get_device_properties(0).total_memory < 16e9) else 36

    for ds, bb, fn in [
        ("AID", "CLIP-ViT-B/16", "aid_clip_vitb16_full.pth"),
        ("NWPU-RESISC45", "CLIP-ViT-B/16", "nwpu_clip_vitb16_full.pth"),
        ("AID", "RemoteCLIP-ViT-B-32", "aid_remoteclip_vitb32_full.pth"),
        ("NWPU-RESISC45", "RemoteCLIP-ViT-B-32", "nwpu_remoteclip_vitb32_full.pth"),
    ]:
        key = f"{ds}__{bb}"
        if key in report and len(report[key]) == len(PROMPT_KEYS):
            print(f"[RESUME] Exp 6 ({key}) already complete!", flush=True)
            continue
        t0 = time.time()
        fp = torch.load(full_packs_dir / fn, map_location="cpu")
        spec = get_split_specs(ds)[0]
        report[key] = {}
        print(f"\n=== PHASE 3B (Exp 6 Prompt Sensitivity, chunk={cs}): {ds} | {bb} ===", flush=True)

        # Build packs & proxy packs for all 4 prompt sets, batch ALL 4 prompt sets together!
        packs_p, pps_p = {}, {}
        p_jobs, p_meta = [], []
        t_jobs, t_meta = [], []
        for pk_name in PROMPT_KEYS:
            pk = build_split_pack(fp, spec, prompt_key=pk_name)
            pps = [make_seen_only_proxy_pack(pk, 0.2, ps, 0.2) for ps in PROXY_SPLIT_SEEDS]
            packs_p[pk_name] = pk
            pps_p[pk_name] = pps
            for mtag, lsp_v in [("pcf_orig", "orig"), ("pcf_centered", "centered")]:
                for pi, pp in enumerate(pps):
                    for ts in [7, 11]:
                        p_jobs.append({
                            "train_features": pp["train_features"], "train_labels": pp["train_labels"],
                            "attributes": pp["attributes"], "seen_classes": pp["seen_classes"],
                            "unseen_classes": pp["unseen_classes"], "test_features": pp["test_features"],
                            "seed": ts, "alpha": 1.0, "beta": 0.1, "lsp_variant": lsp_v,
                        })
                        p_meta.append((pk_name, mtag, pi))
                for seed in SEEDS_5:
                    t_jobs.append({
                        "train_features": pk["train_features"], "train_labels": pk["train_labels"],
                        "attributes": pk["attributes"], "seen_classes": pk["seen_classes"],
                        "unseen_classes": pk["unseen_classes"], "test_features": pk["test_features"],
                        "seed": seed, "alpha": 1.0, "beta": 0.1, "lsp_variant": lsp_v,
                    })
                    t_meta.append((pk_name, mtag, seed))

        p_res = run_spcgan_superbatch(p_jobs, epochs=proxy_epochs, device=device, chunk_size=cs)
        t_res = run_spcgan_superbatch(t_jobs, epochs=target_epochs, device=device, chunk_size=cs)

        # Train shared GenFree real-only linear classifiers ONCE per backbone/dataset (since real visual features don't change across prompts!)
        pk0 = packs_p["llm_v1"]
        pps0 = pps_p["llm_v1"]
        gf_proxy_logits_by_pi = []
        for pp in pps0:
            clfp = train_linear_classifiers_batched(
                pp["train_features"].float().to(device).unsqueeze(0).expand(2, -1, -1),
                pp["train_labels"].long().to(device).unsqueeze(0).expand(2, -1),
                pp["attributes"].size(0), seeds=[7, 11], epochs=50, lr=1e-3, device=device,
            )
            gf_proxy_logits_by_pi.append(eval_batched_classifier_logits(clfp, pp["test_features"], device))
        clf_gf_t = train_linear_classifiers_batched(
            pk0["train_features"].float().to(device).unsqueeze(0).expand(5, -1, -1),
            pk0["train_labels"].long().to(device).unsqueeze(0).expand(5, -1),
            pk0["attributes"].size(0), seeds=SEEDS_5, epochs=50, lr=1e-3, device=device,
        )
        gf_t_logits = eval_batched_classifier_logits(clf_gf_t, pk0["test_features"], device)

        for pk_name in PROMPT_KEYS:
            pk = packs_p[pk_name]
            pps = pps_p[pk_name]
            p_cos_off = get_clip_cos_logits(pk["test_features"], pk["attributes"], device)
            p_cos_pps = [get_clip_cos_logits(pp["test_features"], pp["attributes"], device) for pp in pps]

            # VLM
            g_clip, _, _ = select_best_gamma_single(p_cos_pps, pps, COS_GAMMA_NONNEG)
            s0, u0, h0 = eval_single_logit_with_gamma(p_cos_off, pk["test_labels"], pk["seen_classes"], pk["unseen_classes"], 0.0)
            sc, uc, hc = eval_single_logit_with_gamma(p_cos_off, pk["test_labels"], pk["seen_classes"], pk["unseen_classes"], g_clip)
            aus_c, _ = exact_ausuc_from_logits(p_cos_off, pk["test_labels"], pk["seen_classes"], pk["unseen_classes"])
            zsl_c = compute_zsl_unseen_only(p_cos_off, pk["test_labels"], pk["unseen_classes"])

            # GenFree seen-only
            gf_pl, gf_pc, gf_pk = [], [], []
            for pi, lgs in enumerate(gf_proxy_logits_by_pi):
                for lg in lgs:
                    gf_pl.append(lg); gf_pc.append(p_cos_pps[pi]); gf_pk.append(pps[pi])
            g_gf, e_gf, _, _ = select_best_gamma_eta_fused(gf_pl, gf_pc, gf_pk, GENFREE_SEENONLY_GAMMA, UNIFIED_FUSED_ETA, cls_seen_only_mode=True)
            gf_s, gf_u, gf_h, gf_a = [], [], [], []
            for cl in gf_t_logits:
                pr = fused_probs_from_logits(cl, p_cos_off, pk["seen_classes"], g_gf, g_gf, e_gf, cls_seen_only_mode=True)
                s, u, h = macro_seen_unseen_accuracy(pr.argmax(dim=1), pk["test_labels"], pk["seen_classes"], pk["unseen_classes"])
                aus, _ = sweep_ausuc_fused(cl, p_cos_off, pk["test_labels"], pk["seen_classes"], pk["unseen_classes"], eta=e_gf, cls_seen_only_mode=True)
                gf_s.append(s); gf_u.append(u); gf_h.append(h); gf_a.append(aus)

            # PCF orig & centered
            pcf_out = {}
            for mtag in ["pcf_orig", "pcf_centered"]:
                pl, pc, ppl = [], [], []
                for (pkn, mt, pi), r in zip(p_meta, p_res):
                    if pkn == pk_name and mt == mtag:
                        pl.append(r["test_logits"].to(device)); pc.append(p_cos_pps[pi]); ppl.append(pps[pi])
                g_sel, e_sel, _, _ = select_best_gamma_eta_fused(pl, pc, ppl, UNIFIED_FUSED_GAMMA, UNIFIED_FUSED_ETA)
                ss, us, hs, aus_l, zsl_l = [], [], [], [], []
                for (pkn, mt, seed), r in zip(t_meta, t_res):
                    if pkn == pk_name and mt == mtag:
                        cl = r["test_logits"].to(device)
                        pr = fused_probs_from_logits(cl, p_cos_off, pk["seen_classes"], g_sel, g_sel, e_sel)
                        s, u, h = macro_seen_unseen_accuracy(pr.argmax(dim=1), pk["test_labels"], pk["seen_classes"], pk["unseen_classes"])
                        aus, _ = sweep_ausuc_fused(cl, p_cos_off, pk["test_labels"], pk["seen_classes"], pk["unseen_classes"], eta=e_sel)
                        zu = compute_zsl_unseen_only(pr, pk["test_labels"], pk["unseen_classes"])
                        ss.append(s); us.append(u); hs.append(h); aus_l.append(aus); zsl_l.append(zu)
                pcf_out[mtag] = {
                    "gamma": g_sel, "eta": e_sel,
                    "S_mean": float(np.mean(ss)), "S_std": float(np.std(ss, ddof=1)),
                    "U_mean": float(np.mean(us)), "U_std": float(np.std(us, ddof=1)),
                    "H_mean": float(np.mean(hs)), "H_std": float(np.std(hs, ddof=1)),
                    "AUSUC_mean": float(np.mean(aus_l)), "ZSL_U_mean": float(np.mean(zsl_l)),
                }

            report[key][pk_name] = {
                "vlm_cosine": {"S": s0, "U": u0, "H": h0, "AUSUC": aus_c, "ZSL_U": zsl_c},
                "vlm_calibrated": {"gamma": g_clip, "S": sc, "U": uc, "H": hc, "AUSUC": aus_c, "ZSL_U": zsl_c},
                "genfree_seenonly": {
                    "gamma": g_gf, "eta": e_gf,
                    "S_mean": float(np.mean(gf_s)), "U_mean": float(np.mean(gf_u)),
                    "H_mean": float(np.mean(gf_h)), "H_std": float(np.std(gf_h, ddof=1)),
                    "AUSUC_mean": float(np.mean(gf_a)),
                },
                **pcf_out,
            }
            po = pcf_out["pcf_orig"]; pc = pcf_out["pcf_centered"]
            print(
                f"  {pk_name:18s} | VLM_cal={hc:5.2f} | GenFree={np.mean(gf_h):5.2f} | "
                f"PCF(orig)={po['H_mean']:5.2f}+/-{po['H_std']:4.2f} | PCF(cent)={pc['H_mean']:5.2f}+/-{pc['H_std']:4.2f}",
                flush=True,
            )
        print(f"  Done {ds} | {bb} in {(time.time()-t0)/60.0:.1f} min!", flush=True)
        rep_file.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print(f"Finished Phase 3B (Exp 6) in {(time.time()-t_all)/60.0:.1f} min!", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--full-packs-dir", default="data/full_packs")
    parser.add_argument("--output-dir", default="outputs/revision")
    parser.add_argument(
        "--phases",
        default="p1_aid_clip,p1_nwpu_clip,p1_aid_rclip,p1_nwpu_rclip,p2_exp2_aid,p2_exp2_nwpu,p3_exp5,p3_exp6",
    )
    parser.add_argument("--proxy-epochs", type=int, default=50)
    parser.add_argument("--target-epochs", type=int, default=100)
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    enable_a100_tf32()
    fp_dir = Path(args.full_packs_dir)
    out_root = Path(args.output_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    phases = [x.strip() for x in args.phases.split(",") if x.strip()]

    t_start = time.time()
    for ph in phases:
        if ph == "p1_aid_clip":
            run_phase1_backbone("AID", "clip_vitb16", fp_dir, out_root, device, args.proxy_epochs, args.target_epochs)
        elif ph == "p1_nwpu_clip":
            run_phase1_backbone("NWPU-RESISC45", "clip_vitb16", fp_dir, out_root, device, args.proxy_epochs, args.target_epochs)
        elif ph == "p1_aid_rclip":
            run_phase1_backbone("AID", "remoteclip_vitb32", fp_dir, out_root, device, args.proxy_epochs, args.target_epochs)
        elif ph == "p1_nwpu_rclip":
            run_phase1_backbone("NWPU-RESISC45", "remoteclip_vitb32", fp_dir, out_root, device, args.proxy_epochs, args.target_epochs)
        elif ph == "p2_exp2_aid":
            run_phase2_exp2("AID", fp_dir, out_root, device, args.target_epochs)
        elif ph == "p2_exp2_nwpu":
            run_phase2_exp2("NWPU-RESISC45", fp_dir, out_root, device, args.target_epochs)
        elif ph == "p3_exp5":
            run_phase3_exp5(fp_dir, out_root, device, args.target_epochs)
        elif ph == "p3_exp6":
            run_phase3_exp6(fp_dir, out_root, device, args.proxy_epochs, args.target_epochs)
        else:
            raise ValueError(f"Unknown phase: {ph}")

    print(f"\n=== ALL REQUESTED PHASES COMPLETE in {(time.time()-t_start)/60.0:.1f} min ===", flush=True)


if __name__ == "__main__":
    main()
