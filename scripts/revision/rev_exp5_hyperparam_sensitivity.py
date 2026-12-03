"""Exp 5 (Batched A100): Hyperparameter Sensitivity (Pseudo-Feature Ratio, alpha, tau) & Single-Run Runtime Profiling."""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from batched_rev import eval_batched_classifier_logits, train_spcgan_batched
from common_rev import (
    build_split_pack,
    fused_probs_from_logits,
    get_clip_cos_logits,
    get_split_specs,
    macro_seen_unseen_accuracy,
    sweep_ausuc_fused,
)

SEEDS_5 = [7, 11, 19, 23, 29]


def eval_setting(pack, proto_cos, gamma, eta, device, **kwargs):
    if device == "cuda":
        torch.cuda.synchronize()
    t0 = time.time()
    _, clf = train_spcgan_batched(
        pack["train_features"], pack["train_labels"], pack["attributes"],
        pack["seen_classes"], pack["unseen_classes"], seeds=SEEDS_5,
        device=device, **kwargs,
    )
    if device == "cuda":
        torch.cuda.synchronize()
    elapsed = time.time() - t0
    logits_list = eval_batched_classifier_logits(clf, pack["test_features"], device)
    ss, us, hs, aus_list = [], [], [], []
    for cl in logits_list:
        pr = fused_probs_from_logits(cl, proto_cos, pack["seen_classes"], gamma, gamma, eta)
        s, u, h = macro_seen_unseen_accuracy(pr.argmax(dim=1), pack["test_labels"], pack["seen_classes"], pack["unseen_classes"])
        aus, _ = sweep_ausuc_fused(cl, proto_cos, pack["test_labels"], pack["seen_classes"], pack["unseen_classes"], eta=eta)
        ss.append(s); us.append(u); hs.append(h); aus_list.append(aus)
    return {
        "S_mean": float(np.mean(ss)), "S_std": float(np.std(ss, ddof=1)),
        "U_mean": float(np.mean(us)), "U_std": float(np.std(us, ddof=1)),
        "H_mean": float(np.mean(hs)), "H_std": float(np.std(hs, ddof=1)),
        "AUSUC_mean": float(np.mean(aus_list)), "AUSUC_std": float(np.std(aus_list, ddof=1)),
        "batched_5seed_sec": float(elapsed),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--full-packs-dir", default="data/full_packs")
    parser.add_argument("--exp1-proxy-json", default="outputs/revision/exp1/exp1_proxy_selected.json")
    parser.add_argument("--output-dir", default="outputs/revision/exp5")
    parser.add_argument("--epochs", type=int, default=100)
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    packs_dir = Path(args.full_packs_dir)
    proxy_lookup = json.loads(Path(args.exp1_proxy_json).read_text(encoding="utf-8")) if Path(args.exp1_proxy_json).exists() else {}

    report = {
        "device_name": torch.cuda.get_device_name(0) if device == "cuda" else "cpu",
        "torch_version": torch.__version__,
        "cuda_version": torch.version.cuda,
        "datasets": {},
    }

    for ds, fn, def_g, def_e in [
        ("AID", "aid_clip_vitb16_full.pth", 1.8, 0.8),
        ("NWPU-RESISC45", "nwpu_clip_vitb16_full.pth", 2.0, 0.75),
    ]:
        full_pack = torch.load(packs_dir / fn, map_location="cpu")
        spec = get_split_specs(ds)[0]
        pack = build_split_pack(full_pack, spec, prompt_key="llm_v1")
        tag = f"{ds.lower().replace('-', '_')}_clip_vitb16_{spec['name']}"
        gamma = float(proxy_lookup.get(tag, {}).get("pcf_spcgan", {}).get("gamma", def_g))
        eta = float(proxy_lookup.get(tag, {}).get("pcf_spcgan", {}).get("eta", def_e))
        proto_cos = get_clip_cos_logits(pack["test_features"], pack["attributes"], device)

        print(f"\n=== Exp 5 (Batched): {ds} sensitivity (gamma={gamma}, eta={eta}) ===", flush=True)

        # Single-seed wall-clock timing for Hardware/Runtime section (R2 Minor #8)
        if device == "cuda":
            torch.cuda.synchronize()
        ts0 = time.time()
        _, clf1 = train_spcgan_batched(
            pack["train_features"], pack["train_labels"], pack["attributes"],
            pack["seen_classes"], pack["unseen_classes"], seeds=[7],
            epochs=args.epochs, lsp_variant="orig", use_lcon=True, alpha=1.0, beta=0.1, device=device,
        )
        if device == "cuda":
            torch.cuda.synchronize()
        single_train_sec = time.time() - ts0
        ti0 = time.time()
        cl1 = eval_batched_classifier_logits(clf1, pack["test_features"], device)[0]
        _ = fused_probs_from_logits(cl1, proto_cos, pack["seen_classes"], gamma, gamma, eta).argmax(dim=1)
        if device == "cuda":
            torch.cuda.synchronize()
        infer_ms = (time.time() - ti0) * 1000.0
        print(f"  Timing (1 seed): train={single_train_sec:.2f}s, inference={infer_ms:.2f}ms", flush=True)

        ratio_results = []
        for ns, nu in [(0, 500), (0, 1000), (50, 200), (50, 500), (50, 1000), (50, 2000), (200, 1000), (500, 1000)]:
            res = eval_setting(
                pack, proto_cos, gamma, eta, device,
                epochs=args.epochs, lsp_variant="orig", use_lcon=True, alpha=1.0, beta=0.1,
                fake_seen_per_class=ns, fake_unseen_per_class=nu,
            )
            ratio_results.append({"fake_seen": ns, "fake_unseen": nu, **res})
            print(f"  N_syn=({ns:3d},{nu:4d}) | S={res['S_mean']:5.2f} U={res['U_mean']:5.2f} H={res['H_mean']:5.2f}+/-{res['H_std']:4.2f} | AUSUC={res['AUSUC_mean']:5.2f}", flush=True)

        alpha_results = []
        for alpha in [0.0, 0.1, 0.5, 1.0, 2.0, 5.0]:
            res = eval_setting(
                pack, proto_cos, gamma, eta, device,
                epochs=args.epochs, lsp_variant=("orig" if alpha > 0 else "none"), use_lcon=True, alpha=alpha, beta=0.1,
            )
            alpha_results.append({"alpha": alpha, **res})
            print(f"  alpha={alpha:3.1f} | S={res['S_mean']:5.2f} U={res['U_mean']:5.2f} H={res['H_mean']:5.2f}+/-{res['H_std']:4.2f} | AUSUC={res['AUSUC_mean']:5.2f}", flush=True)

        tau_results = []
        for tau in [0.05, 0.07, 0.1, 0.2, 0.5]:
            res = eval_setting(
                pack, proto_cos, gamma, eta, device,
                epochs=args.epochs, lsp_variant="orig", use_lcon=True, alpha=1.0, beta=0.1, tau_con=tau,
            )
            tau_results.append({"tau_con": tau, **res})
            print(f"  tau={tau:4.2f} | S={res['S_mean']:5.2f} U={res['U_mean']:5.2f} H={res['H_mean']:5.2f}+/-{res['H_std']:4.2f} | AUSUC={res['AUSUC_mean']:5.2f}", flush=True)

        report["datasets"][ds] = {
            "gamma": gamma, "eta": eta,
            "single_run_train_sec": round(single_train_sec, 3),
            "inference_ms": round(infer_ms, 3),
            "pseudo_feature_ratio": ratio_results,
            "alpha_sensitivity": alpha_results,
            "tau_sensitivity": tau_results,
        }

    (out_dir / "exp5_sensitivity_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nSaved Exp 5 outputs to {out_dir}", flush=True)


if __name__ == "__main__":
    main()
