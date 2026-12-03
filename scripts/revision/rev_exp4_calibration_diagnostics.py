"""Exp 4 (Batched A100): Proxy-H Surface, Transferability Diagnostic, Separate (gamma_cls, gamma_proto), and T Tuning."""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from scipy import stats

from batched_rev import eval_batched_classifier_logits, train_spcgan_batched
from common_rev import (
    build_split_pack,
    fused_probs_from_logits,
    get_clip_cos_logits,
    get_split_specs,
    macro_seen_unseen_accuracy,
    make_seen_only_proxy_pack,
)
from stats_rev import bootstrap_mean_diff_ci, exact_paired_permutation_test

SEEDS_10 = [7, 11, 19, 23, 29, 31, 37, 41, 43, 47]
UNIFIED_GAMMA = [0.0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 1.75, 2.0, 2.25, 2.5, 2.75, 3.0, 3.5, 4.0, 5.0]
UNIFIED_ETA = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95, 1.0]

DECOUPLED_G_CLS = [0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0]
DECOUPLED_G_PROTO = [-1.0, -0.5, -0.25, 0.0, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 2.5, 3.0]
DECOUPLED_ETA = [0.2, 0.4, 0.5, 0.6, 0.7, 0.75, 0.8, 0.85, 0.9]
TEMP_GRID = [0.01, 0.02, 0.03, 0.05, 0.07, 0.10, 0.15, 0.20]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--full-packs-dir", default="data/full_packs")
    parser.add_argument("--output-dir", default="outputs/revision/exp4")
    parser.add_argument("--epochs", type=int, default=100)
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    packs_dir = Path(args.full_packs_dir)

    report = {}
    for ds, fn in [("AID", "aid_clip_vitb16_full.pth"), ("NWPU-RESISC45", "nwpu_clip_vitb16_full.pth")]:
        t0 = time.time()
        full_pack = torch.load(packs_dir / fn, map_location="cpu")
        spec = get_split_specs(ds)[0]
        pack = build_split_pack(full_pack, spec, prompt_key="llm_v1")
        print(f"\n=== Exp 4 (Batched): {ds} calibration diagnostics ===", flush=True)

        proxy_packs = [make_seen_only_proxy_pack(pack, 0.2, ps, 0.2) for ps in [7, 11, 19]]
        p_cls_logits, p_proto_cos, p_pks = [], [], []
        for pp in proxy_packs:
            pcos = get_clip_cos_logits(pp["test_features"], pp["attributes"], device)
            _, clf_p = train_spcgan_batched(
                pp["train_features"], pp["train_labels"], pp["attributes"],
                pp["seen_classes"], pp["unseen_classes"], seeds=[7, 11, 19],
                epochs=args.epochs, lsp_variant="orig", use_lcon=True, alpha=1.0, beta=0.1, device=device,
            )
            for lg in eval_batched_classifier_logits(clf_p, pp["test_features"], device):
                p_cls_logits.append(lg); p_proto_cos.append(pcos); p_pks.append(pp)

        t_proto_cos = get_clip_cos_logits(pack["test_features"], pack["attributes"], device)
        _, clf_t = train_spcgan_batched(
            pack["train_features"], pack["train_labels"], pack["attributes"],
            pack["seen_classes"], pack["unseen_classes"], seeds=SEEDS_10,
            epochs=args.epochs, lsp_variant="orig", use_lcon=True, alpha=1.0, beta=0.1, device=device,
        )
        t_cls_logits = eval_batched_classifier_logits(clf_t, pack["test_features"], device)

        surface_rows = []
        for g in UNIFIED_GAMMA:
            for e in UNIFIED_ETA:
                p_hs = []
                for cl, pc, pp in zip(p_cls_logits, p_proto_cos, p_pks):
                    pr = fused_probs_from_logits(cl, pc, pp["seen_classes"], g, g, e, temperature=0.07, active_classes=pp["active_classes"])
                    _, _, h = macro_seen_unseen_accuracy(pr.argmax(dim=1), pp["test_labels"], pp["seen_classes"], pp["unseen_classes"])
                    p_hs.append(h)
                t_hs, t_ss, t_us = [], [], []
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
        spearman_r, spearman_p = stats.spearmanr(p_arr, t_arr)
        pearson_r, pearson_p = stats.pearsonr(p_arr, t_arr)
        best_proxy = max(surface_rows, key=lambda r: r["proxy_H_mean"])
        best_oracle = max(surface_rows, key=lambda r: r["target_H_mean"])
        regret = best_oracle["target_H_mean"] - best_proxy["target_H_mean"]

        print(
            f"  Transferability: Spearman={spearman_r:.4f}, Pearson={pearson_r:.4f} | "
            f"Proxy ({best_proxy['gamma']}, {best_proxy['eta']}) -> Target H={best_proxy['target_H_mean']:.2f} | "
            f"Oracle ({best_oracle['gamma']}, {best_oracle['eta']}) -> Target H={best_oracle['target_H_mean']:.2f} | Regret={regret:.2f} pp",
            flush=True,
        )

        # Decoupled (gamma_cls, gamma_proto, eta) at T=0.07
        best_dec = None; best_dec_h = -1.0
        for gc in DECOUPLED_G_CLS:
            for gp in DECOUPLED_G_PROTO:
                for e in DECOUPLED_ETA:
                    p_hs = []
                    for cl, pc, pp in zip(p_cls_logits, p_proto_cos, p_pks):
                        pr = fused_probs_from_logits(cl, pc, pp["seen_classes"], gc, gp, e, temperature=0.07, active_classes=pp["active_classes"])
                        _, _, h = macro_seen_unseen_accuracy(pr.argmax(dim=1), pp["test_labels"], pp["seen_classes"], pp["unseen_classes"])
                        p_hs.append(h)
                    mh = float(np.mean(p_hs))
                    if mh > best_dec_h:
                        best_dec_h = mh; best_dec = (gc, gp, e)

        gc_sel, gp_sel, e_dec_sel = best_dec
        shared_S, shared_U, shared_H = [], [], []
        dec_S, dec_U, dec_H = [], [], []
        for cl in t_cls_logits:
            pr1 = fused_probs_from_logits(cl, t_proto_cos, pack["seen_classes"], best_proxy["gamma"], best_proxy["gamma"], best_proxy["eta"], temperature=0.07)
            s1, u1, h1 = macro_seen_unseen_accuracy(pr1.argmax(dim=1), pack["test_labels"], pack["seen_classes"], pack["unseen_classes"])
            shared_S.append(s1); shared_U.append(u1); shared_H.append(h1)

            pr2 = fused_probs_from_logits(cl, t_proto_cos, pack["seen_classes"], gc_sel, gp_sel, e_dec_sel, temperature=0.07)
            s2, u2, h2 = macro_seen_unseen_accuracy(pr2.argmax(dim=1), pack["test_labels"], pack["seen_classes"], pack["unseen_classes"])
            dec_S.append(s2); dec_U.append(u2); dec_H.append(h2)

        diff_dec, p_dec = exact_paired_permutation_test(dec_H, shared_H)
        boot_dec = bootstrap_mean_diff_ci(dec_H, shared_H)
        print(
            f"  Shared ({best_proxy['gamma']}, {best_proxy['eta']}): H={np.mean(shared_H):.2f}+/-{np.std(shared_H, ddof=1):.2f} | "
            f"Decoupled ({gc_sel}, {gp_sel}, {e_dec_sel}): H={np.mean(dec_H):.2f}+/-{np.std(dec_H, ddof=1):.2f} (diff={diff_dec:+.2f}, p={p_dec:.4f})",
            flush=True,
        )

        # Temperature T sweep
        temp_rows = []
        for T in TEMP_GRID:
            scale = 0.07 / T
            gp_grid_T = sorted(set(round(x * scale, 4) for x in [-0.5, 0.0, 0.25, 0.5, 1.0, 1.5, 2.0, 2.5]))
            g_shared_T = sorted(set(UNIFIED_GAMMA + [round(x * scale, 4) for x in [0.5, 1.0, 1.5, 2.0]]))
            b_sh = (0.0, 0.75); b_sh_h = -1.0
            for g in g_shared_T:
                for e in [0.4, 0.5, 0.6, 0.7, 0.75, 0.8, 0.85, 0.9]:
                    p_hs = []
                    for cl, pc, pp in zip(p_cls_logits, p_proto_cos, p_pks):
                        pr = fused_probs_from_logits(cl, pc, pp["seen_classes"], g, g, e, temperature=T, active_classes=pp["active_classes"])
                        _, _, h = macro_seen_unseen_accuracy(pr.argmax(dim=1), pp["test_labels"], pp["seen_classes"], pp["unseen_classes"])
                        p_hs.append(h)
                    mh = float(np.mean(p_hs))
                    if mh > b_sh_h:
                        b_sh_h = mh; b_sh = (g, e)

            b_dc = (1.5, 1.0, 0.75); b_dc_h = -1.0
            for gc in [0.0, 1.0, 1.5, 2.0, 2.5, 3.0, 4.0]:
                for gp in gp_grid_T:
                    for e in [0.5, 0.6, 0.7, 0.75, 0.8, 0.85]:
                        p_hs = []
                        for cl, pc, pp in zip(p_cls_logits, p_proto_cos, p_pks):
                            pr = fused_probs_from_logits(cl, pc, pp["seen_classes"], gc, gp, e, temperature=T, active_classes=pp["active_classes"])
                            _, _, h = macro_seen_unseen_accuracy(pr.argmax(dim=1), pp["test_labels"], pp["seen_classes"], pp["unseen_classes"])
                            p_hs.append(h)
                        mh = float(np.mean(p_hs))
                        if mh > b_dc_h:
                            b_dc_h = mh; b_dc = (gc, gp, e)

            sh_t_hs, dc_t_hs = [], []
            for cl in t_cls_logits:
                pr1 = fused_probs_from_logits(cl, t_proto_cos, pack["seen_classes"], b_sh[0], b_sh[0], b_sh[1], temperature=T)
                sh_t_hs.append(macro_seen_unseen_accuracy(pr1.argmax(dim=1), pack["test_labels"], pack["seen_classes"], pack["unseen_classes"])[2])
                pr2 = fused_probs_from_logits(cl, t_proto_cos, pack["seen_classes"], b_dc[0], b_dc[1], b_dc[2], temperature=T)
                dc_t_hs.append(macro_seen_unseen_accuracy(pr2.argmax(dim=1), pack["test_labels"], pack["seen_classes"], pack["unseen_classes"])[2])

            temp_rows.append({
                "T": T,
                "shared_gamma": b_sh[0], "shared_eta": b_sh[1], "shared_proxy_H": b_sh_h,
                "shared_target_H_mean": float(np.mean(sh_t_hs)), "shared_target_H_std": float(np.std(sh_t_hs, ddof=1)),
                "dec_gc": b_dc[0], "dec_gp": b_dc[1], "dec_eta": b_dc[2], "dec_proxy_H": b_dc_h,
                "dec_target_H_mean": float(np.mean(dc_t_hs)), "dec_target_H_std": float(np.std(dc_t_hs, ddof=1)),
            })
            tr = temp_rows[-1]
            print(f"  T={T:4.2f} | shared({tr['shared_gamma']:.2f},{tr['shared_eta']:.2f})->H={tr['shared_target_H_mean']:.2f} | dec({tr['dec_gc']:.2f},{tr['dec_gp']:.2f},{tr['dec_eta']:.2f})->H={tr['dec_target_H_mean']:.2f}", flush=True)

        report[ds] = {
            "surface": surface_rows,
            "transferability": {
                "spearman_rho": float(spearman_r), "spearman_p": float(spearman_p),
                "pearson_r": float(pearson_r), "pearson_p": float(pearson_p),
                "proxy_selected": best_proxy, "oracle_best": best_oracle, "regret_H": float(regret),
            },
            "shared_vs_decoupled_T007": {
                "shared_gamma": best_proxy["gamma"], "shared_eta": best_proxy["eta"],
                "shared_S_mean": float(np.mean(shared_S)), "shared_U_mean": float(np.mean(shared_U)),
                "shared_H_mean": float(np.mean(shared_H)), "shared_H_std": float(np.std(shared_H, ddof=1)),
                "decoupled_gc": gc_sel, "decoupled_gp": gp_sel, "decoupled_eta": e_dec_sel, "decoupled_proxy_H": best_dec_h,
                "decoupled_S_mean": float(np.mean(dec_S)), "decoupled_U_mean": float(np.mean(dec_U)),
                "decoupled_H_mean": float(np.mean(dec_H)), "decoupled_H_std": float(np.std(dec_H, ddof=1)),
                "p_perm_exact": float(p_dec), **boot_dec,
            },
            "temperature_sweep": temp_rows,
        }
        print(f"Finished Exp 4 for {ds} in {time.time()-t0:.1f}s", flush=True)

    (out_dir / "exp4_full_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nSaved Exp 4 outputs to {out_dir}", flush=True)


if __name__ == "__main__":
    main()
