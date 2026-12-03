"""Exp 6 (Batched A100): Prompt & Class Description Sensitivity Ablation (R2 Major #9)."""

import argparse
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
    compute_zsl_unseen_only,
    eval_single_logit_with_gamma,
    exact_ausuc_from_logits,
    fused_probs_from_logits,
    get_clip_cos_logits,
    get_split_specs,
    macro_seen_unseen_accuracy,
    make_seen_only_proxy_pack,
    select_best_gamma_eta_fused,
    select_best_gamma_single,
    sweep_ausuc_fused,
)

SEEDS_5 = [7, 11, 19, 23, 29]
PROMPT_KEYS = ["plain_template", "generic_ensemble", "llm_v1", "llm_v2"]
COS_GAMMA_NONNEG = [0.0, 0.005, 0.01, 0.015, 0.02, 0.03, 0.04, 0.05, 0.08, 0.10]
UNIFIED_GAMMA = [0.0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 1.75, 2.0, 2.25, 2.5, 3.0, 3.5, 4.0]
UNIFIED_ETA = [0.0, 0.2, 0.4, 0.5, 0.6, 0.7, 0.75, 0.8, 0.85, 0.9, 1.0]
GENFREE_SO_GAMMA = [-1.0, -0.5, 0.0, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 2.5, 3.0]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--full-packs-dir", default="data/full_packs")
    parser.add_argument("--output-dir", default="outputs/revision/exp6")
    parser.add_argument("--epochs", type=int, default=100)
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    packs_dir = Path(args.full_packs_dir)

    report = {}
    configs = [
        ("AID", "CLIP-ViT-B/16", "aid_clip_vitb16_full.pth"),
        ("NWPU-RESISC45", "CLIP-ViT-B/16", "nwpu_clip_vitb16_full.pth"),
        ("AID", "RemoteCLIP-ViT-B-32", "aid_remoteclip_vitb32_full.pth"),
        ("NWPU-RESISC45", "RemoteCLIP-ViT-B-32", "nwpu_remoteclip_vitb32_full.pth"),
    ]

    for ds, bb, fn in configs:
        full_pack = torch.load(packs_dir / fn, map_location="cpu")
        spec = get_split_specs(ds)[0]
        key = f"{ds}__{bb}"
        report[key] = {}
        print(f"\n=== Exp 6 (Batched Prompt Sensitivity): {ds} | {bb} ===", flush=True)

        for pkey in PROMPT_KEYS:
            t0 = time.time()
            pack = build_split_pack(full_pack, spec, prompt_key=pkey)
            proxy_packs = [make_seen_only_proxy_pack(pack, 0.2, ps, 0.2) for ps in [7, 11, 19]]
            proto_cos_off = get_clip_cos_logits(pack["test_features"], pack["attributes"], device)

            # 1. VLM cosine & calibrated
            p_clip = [get_clip_cos_logits(pp["test_features"], pp["attributes"], device) for pp in proxy_packs]
            g_clip, _, _ = select_best_gamma_single(p_clip, proxy_packs, COS_GAMMA_NONNEG)
            s_c0, u_c0, h_c0 = eval_single_logit_with_gamma(proto_cos_off, pack["test_labels"], pack["seen_classes"], pack["unseen_classes"], 0.0)
            s_cc, u_cc, h_cc = eval_single_logit_with_gamma(proto_cos_off, pack["test_labels"], pack["seen_classes"], pack["unseen_classes"], g_clip)
            aus_c, _ = exact_ausuc_from_logits(proto_cos_off, pack["test_labels"], pack["seen_classes"], pack["unseen_classes"])
            zsl_c = compute_zsl_unseen_only(proto_cos_off, pack["test_labels"], pack["unseen_classes"])

            # 2. GenFree Linear(seen-only) + Fusion (batched!)
            gf_pl, gf_pc, gf_pk = [], [], []
            for pp in proxy_packs:
                pcos = get_clip_cos_logits(pp["test_features"], pp["attributes"], device)
                clf_p = train_linear_classifiers_batched(
                    pp["train_features"].float().to(device).unsqueeze(0).expand(2, -1, -1),
                    pp["train_labels"].long().to(device).unsqueeze(0).expand(2, -1),
                    pp["attributes"].size(0), seeds=[7, 11], epochs=50, lr=1e-3, device=device,
                )
                for lg in eval_batched_classifier_logits(clf_p, pp["test_features"], device):
                    gf_pl.append(lg); gf_pc.append(pcos); gf_pk.append(pp)
            g_gf, e_gf, _, _ = select_best_gamma_eta_fused(gf_pl, gf_pc, gf_pk, GENFREE_SO_GAMMA, UNIFIED_ETA, cls_seen_only_mode=True)

            clf_gf = train_linear_classifiers_batched(
                pack["train_features"].float().to(device).unsqueeze(0).expand(5, -1, -1),
                pack["train_labels"].long().to(device).unsqueeze(0).expand(5, -1),
                pack["attributes"].size(0), seeds=SEEDS_5, epochs=50, lr=1e-3, device=device,
            )
            gf_s, gf_u, gf_h, gf_a = [], [], [], []
            for cl in eval_batched_classifier_logits(clf_gf, pack["test_features"], device):
                pr = fused_probs_from_logits(cl, proto_cos_off, pack["seen_classes"], g_gf, g_gf, e_gf, cls_seen_only_mode=True)
                s, u, h = macro_seen_unseen_accuracy(pr.argmax(dim=1), pack["test_labels"], pack["seen_classes"], pack["unseen_classes"])
                aus, _ = sweep_ausuc_fused(cl, proto_cos_off, pack["test_labels"], pack["seen_classes"], pack["unseen_classes"], eta=e_gf, cls_seen_only_mode=True)
                gf_s.append(s); gf_u.append(u); gf_h.append(h); gf_a.append(aus)

            # 3. PCF-SPCGAN (orig) & PCF-SPCGAN (centered) — batched!
            pcf_res = {}
            for mlabel, lsp_v in [("pcf_orig", "orig"), ("pcf_centered", "centered")]:
                p_cl, p_pc, p_pk = [], [], []
                for pp in proxy_packs:
                    pcos = get_clip_cos_logits(pp["test_features"], pp["attributes"], device)
                    _, clf_p = train_spcgan_batched(
                        pp["train_features"], pp["train_labels"], pp["attributes"],
                        pp["seen_classes"], pp["unseen_classes"], seeds=[7, 11],
                        epochs=args.epochs, lsp_variant=lsp_v, use_lcon=True, alpha=1.0, beta=0.1, device=device,
                    )
                    for lg in eval_batched_classifier_logits(clf_p, pp["test_features"], device):
                        p_cl.append(lg); p_pc.append(pcos); p_pk.append(pp)
                g_sel, e_sel, _, _ = select_best_gamma_eta_fused(p_cl, p_pc, p_pk, UNIFIED_GAMMA, UNIFIED_ETA)

                _, clf_t = train_spcgan_batched(
                    pack["train_features"], pack["train_labels"], pack["attributes"],
                    pack["seen_classes"], pack["unseen_classes"], seeds=SEEDS_5,
                    epochs=args.epochs, lsp_variant=lsp_v, use_lcon=True, alpha=1.0, beta=0.1, device=device,
                )
                ss, us, hs, aus_l, zsl_l = [], [], [], [], []
                for cl in eval_batched_classifier_logits(clf_t, pack["test_features"], device):
                    pr = fused_probs_from_logits(cl, proto_cos_off, pack["seen_classes"], g_sel, g_sel, e_sel)
                    s, u, h = macro_seen_unseen_accuracy(pr.argmax(dim=1), pack["test_labels"], pack["seen_classes"], pack["unseen_classes"])
                    aus, _ = sweep_ausuc_fused(cl, proto_cos_off, pack["test_labels"], pack["seen_classes"], pack["unseen_classes"], eta=e_sel)
                    zu = compute_zsl_unseen_only(pr, pack["test_labels"], pack["unseen_classes"])
                    ss.append(s); us.append(u); hs.append(h); aus_l.append(aus); zsl_l.append(zu)
                pcf_res[mlabel] = {
                    "gamma": g_sel, "eta": e_sel,
                    "S_mean": float(np.mean(ss)), "S_std": float(np.std(ss, ddof=1)),
                    "U_mean": float(np.mean(us)), "U_std": float(np.std(us, ddof=1)),
                    "H_mean": float(np.mean(hs)), "H_std": float(np.std(hs, ddof=1)),
                    "AUSUC_mean": float(np.mean(aus_l)), "ZSL_U_mean": float(np.mean(zsl_l)),
                }

            report[key][pkey] = {
                "vlm_cosine": {"S": s_c0, "U": u_c0, "H": h_c0, "AUSUC": aus_c, "ZSL_U": zsl_c},
                "vlm_calibrated": {"gamma": g_clip, "S": s_cc, "U": u_cc, "H": h_cc, "AUSUC": aus_c, "ZSL_U": zsl_c},
                "genfree_seenonly": {
                    "gamma": g_gf, "eta": e_gf,
                    "S_mean": float(np.mean(gf_s)), "U_mean": float(np.mean(gf_u)),
                    "H_mean": float(np.mean(gf_h)), "H_std": float(np.std(gf_h, ddof=1)),
                    "AUSUC_mean": float(np.mean(gf_a)),
                },
                **pcf_res,
            }
            po = pcf_res["pcf_orig"]; pc = pcf_res["pcf_centered"]
            print(
                f"  {pkey:18s} | VLM_cal H={h_cc:5.2f} | GenFree H={np.mean(gf_h):5.2f} | "
                f"PCF(orig) H={po['H_mean']:5.2f}+/-{po['H_std']:4.2f} | PCF(cent) H={pc['H_mean']:5.2f}+/-{pc['H_std']:4.2f} ({time.time()-t0:.1f}s)",
                flush=True,
            )

    (out_dir / "exp6_prompt_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nSaved Exp 6 outputs to {out_dir}", flush=True)


if __name__ == "__main__":
    main()
