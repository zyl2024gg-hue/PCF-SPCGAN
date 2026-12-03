"""Exp 7 (Batched A100): 10-Seed Averaged Per-Class Accuracies, Confusion Matrices & Real+Generated Features for t-SNE."""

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
)

SEEDS_10 = [7, 11, 19, 23, 29, 31, 37, 41, 43, 47]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--full-packs-dir", default="data/full_packs")
    parser.add_argument("--exp1-proxy-json", default="outputs/revision/exp1/exp1_proxy_selected.json")
    parser.add_argument("--output-dir", default="outputs/revision/exp7")
    parser.add_argument("--epochs", type=int, default=100)
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    packs_dir = Path(args.full_packs_dir)
    proxy_lookup = json.loads(Path(args.exp1_proxy_json).read_text(encoding="utf-8")) if Path(args.exp1_proxy_json).exists() else {}

    report = {}
    for ds, fn, def_g, def_e in [
        ("AID", "aid_clip_vitb16_full.pth", 1.8, 0.8),
        ("NWPU-RESISC45", "nwpu_clip_vitb16_full.pth", 2.0, 0.75),
    ]:
        t0 = time.time()
        full_pack = torch.load(packs_dir / fn, map_location="cpu")
        spec = get_split_specs(ds)[0]
        pack = build_split_pack(full_pack, spec, prompt_key="llm_v1")
        tag = f"{ds.lower().replace('-', '_')}_clip_vitb16_{spec['name']}"
        gamma = float(proxy_lookup.get(tag, {}).get("pcf_spcgan", {}).get("gamma", def_g))
        eta = float(proxy_lookup.get(tag, {}).get("pcf_spcgan", {}).get("eta", def_e))

        class_names = pack["class_names"]
        num_classes = len(class_names)
        seen_set = set(pack["seen_classes"])
        proto_cos = get_clip_cos_logits(pack["test_features"], pack["attributes"], device)
        labels_np = pack["test_labels"].numpy()

        print(f"\n=== Exp 7 (Batched 10-seed diagnostics): {ds} (gamma={gamma}, eta={eta}) ===", flush=True)
        _, clf_k, (fs_x_k, fs_y_k), (fu_x_k, fu_y_k) = train_spcgan_batched(
            pack["train_features"], pack["train_labels"], pack["attributes"],
            pack["seen_classes"], pack["unseen_classes"], seeds=SEEDS_10,
            epochs=args.epochs, lsp_variant="orig", use_lcon=True, alpha=1.0, beta=0.1,
            device=device, return_synthetic=True,
        )
        logits_list = eval_batched_classifier_logits(clf_k, pack["test_features"], device)

        cm_per_seed, acc_per_seed = [], []
        tsne_bundle = None
        for idx_s, (seed, cl) in enumerate(zip(SEEDS_10, logits_list)):
            pr = fused_probs_from_logits(cl, proto_cos, pack["seen_classes"], gamma, gamma, eta)
            preds_np = pr.argmax(dim=1).cpu().numpy()

            cm = np.zeros((num_classes, num_classes), dtype=np.float64)
            for y, p in zip(labels_np, preds_np):
                cm[y, p] += 1.0
            row_sums = cm.sum(axis=1, keepdims=True)
            cm_norm = np.divide(cm, row_sums, out=np.zeros_like(cm), where=row_sums > 0) * 100.0
            cm_per_seed.append(cm_norm)
            acc_per_seed.append(np.diag(cm_norm))

            if idx_s == 0:
                fs_x, fs_y = fs_x_k[0], fs_y_k[0]
                fu_x, fu_y = fu_x_k[0], fu_y_k[0]
                gen_feats_list, gen_labels_list = [], []
                for c in pack["seen_classes"]:
                    m = fs_y == c
                    gen_feats_list.append(fs_x[m][:50])
                    gen_labels_list.append(fs_y[m][:50])
                for c in pack["unseen_classes"]:
                    m = fu_y == c
                    gen_feats_list.append(fu_x[m][:50])
                    gen_labels_list.append(fu_y[m][:50])
                tsne_bundle = {
                    "dataset": ds, "seed": seed,
                    "class_names": class_names,
                    "seen_classes": pack["seen_classes"],
                    "unseen_classes": pack["unseen_classes"],
                    "real_test_features": pack["test_features"].cpu(),
                    "real_test_labels": pack["test_labels"].cpu(),
                    "real_test_preds": torch.tensor(preds_np, dtype=torch.long),
                    "gen_features": torch.cat(gen_feats_list, dim=0),
                    "gen_labels": torch.cat(gen_labels_list, dim=0),
                }

        cm_stack = np.stack(cm_per_seed, axis=0)
        cm_mean = cm_stack.mean(axis=0)
        cm_std = cm_stack.std(axis=0, ddof=1)
        acc_stack = np.stack(acc_per_seed, axis=0)

        per_class = [
            {
                "class_id": cid, "class_name": cname,
                "split": "seen" if cid in seen_set else "unseen",
                "acc_mean": float(acc_stack[:, cid].mean()),
                "acc_std": float(acc_stack[:, cid].std(ddof=1)),
            }
            for cid, cname in enumerate(class_names)
        ]

        top_conf = []
        for i in range(num_classes):
            for j in range(num_classes):
                if i == j or cm_mean[i, j] < 1.0:
                    continue
                top_conf.append({
                    "true_class": class_names[i], "true_split": "seen" if i in seen_set else "unseen",
                    "pred_class": class_names[j], "pred_split": "seen" if j in seen_set else "unseen",
                    "rate_mean": float(cm_mean[i, j]), "rate_std": float(cm_std[i, j]),
                })
        top_conf.sort(key=lambda x: x["rate_mean"], reverse=True)

        unseen_sorted = sorted([r for r in per_class if r["split"] == "unseen"], key=lambda r: r["acc_mean"])
        seen_sorted = sorted([r for r in per_class if r["split"] == "seen"], key=lambda r: r["acc_mean"])
        print("  Hardest unseen (10-seed):", [(r["class_name"], round(r["acc_mean"], 1), round(r["acc_std"], 1)) for r in unseen_sorted[:6]])
        print("  Hardest seen (10-seed):", [(r["class_name"], round(r["acc_mean"], 1), round(r["acc_std"], 1)) for r in seen_sorted[:6]])
        for tc in top_conf[:8]:
            print(f"    {tc['true_class']} ({tc['true_split']}) -> {tc['pred_class']} ({tc['pred_split']}): {tc['rate_mean']:.1f}% +/- {tc['rate_std']:.1f}%")

        safe_ds = ds.lower().replace("-", "_")
        torch.save(tsne_bundle, out_dir / f"{safe_ds}_tsne_real_and_gen.pt")
        np.save(out_dir / f"{safe_ds}_cm_mean_10seed.npy", cm_mean)
        np.save(out_dir / f"{safe_ds}_cm_std_10seed.npy", cm_std)

        report[ds] = {
            "gamma": gamma, "eta": eta,
            "class_names": class_names, "seen_classes": pack["seen_classes"], "unseen_classes": pack["unseen_classes"],
            "per_class_10seed": per_class, "top_confusions_10seed": top_conf[:30],
        }
        print(f"Finished Exp 7 for {ds} in {time.time()-t0:.1f}s", flush=True)

    (out_dir / "exp7_diagnostics_10seed.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nSaved Exp 7 outputs to {out_dir}", flush=True)


if __name__ == "__main__":
    main()
