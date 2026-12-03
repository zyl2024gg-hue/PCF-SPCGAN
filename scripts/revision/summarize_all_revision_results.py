"""Aggregate ALL revision experimental outputs (Exp 1 - Exp 7) into a single verified report."""

import csv
import json
from pathlib import Path
import numpy as np

REV = Path(r"D:\zero-shot2\outputs\revision")
OUT_MD = REV / "MASTER_REVISION_RESULTS.md"


def fmt_ms(vals):
    arr = np.asarray(vals, dtype=np.float64)
    if len(arr) == 1:
        return f"{arr[0]:.2f}"
    return f"{arr.mean():.2f} +/- {arr.std(ddof=1):.2f}"


def main():
    lines = ["# Master Revision Experimental Results (Verified from A100 Outputs)\n"]

    # -----------------------------------------------------------------------
    # EXP 1: Main Benchmark (v1_lex + 5 random splits + 25/5 AID splits)
    # -----------------------------------------------------------------------
    raw_csv = REV / "exp1" / "exp1_all_raw.csv"
    if raw_csv.exists():
        rows = list(csv.DictReader(raw_csv.open(encoding="utf-8")))
        proxy_sel = json.loads((REV / "exp1" / "exp1_proxy_selected.json").read_text(encoding="utf-8"))
        lines.append("## Experiment 1: Main Benchmark, Generator-Free Controls, Fair Baselines & Multi-Split\n")

        for ds in ["AID", "NWPU-RESISC45"]:
            for bb in ["CLIP-ViT-B/16", "RemoteCLIP-ViT-B-32"]:
                sub_bb = [r for r in rows if r["dataset"] == ds and r["backbone"] == bb]
                if not sub_bb:
                    continue
                groups = sorted(set(r["split_group"] for r in sub_bb))
                for grp in groups:
                    sub = [r for r in sub_bb if r["split_group"] == grp]
                    splits = sorted(set(r["split_name"] for r in sub))
                    methods = []
                    for r in sub:
                        if r["method"] not in methods:
                            methods.append(r["method"])
                    lines.append(f"### {ds} | {bb} | Split group: `{grp}` ({len(splits)} splits)\n")
                    if len(splits) == 1:
                        lines.append("| Method | Calib | Runs | S (%) | U (%) | H (%) | AUSUC (%) | ZSL U (%) | Gamma | Eta |")
                        lines.append("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|")
                        for m in methods:
                            mr = [r for r in sub if r["method"] == m]
                            lines.append(
                                f"| {m} | {mr[0]['calibrated']} | {len(mr)} | "
                                f"{fmt_ms([float(r['S']) for r in mr])} | "
                                f"{fmt_ms([float(r['U']) for r in mr])} | "
                                f"{fmt_ms([float(r['H']) for r in mr])} | "
                                f"{fmt_ms([float(r['AUSUC']) for r in mr])} | "
                                f"{fmt_ms([float(r['ZSL_U']) for r in mr])} | "
                                f"{mr[0]['gamma']} | {mr[0]['eta']} |"
                            )
                    else:
                        # Decompose across-split std vs mean within-split seed std!
                        lines.append("| Method | Calib | Splits x Seeds | S (split mean+/-std) | U (split mean+/-std) | H (split mean+/-std) | Within-split seed std(H) | AUSUC (split mean+/-std) | ZSL U (split mean+/-std) |")
                        lines.append("|---|---|---|---:|---:|---:|---:|---:|---:|")
                        for m in methods:
                            s_sp, u_sp, h_sp, a_sp, z_sp, seed_stds = [], [], [], [], [], []
                            n_seeds_each = 0
                            for sp in splits:
                                mr = [r for r in sub if r["method"] == m and r["split_name"] == sp]
                                if not mr:
                                    continue
                                n_seeds_each = len(mr)
                                s_sp.append(np.mean([float(r["S"]) for r in mr]))
                                u_sp.append(np.mean([float(r["U"]) for r in mr]))
                                h_vals = [float(r["H"]) for r in mr]
                                h_sp.append(np.mean(h_vals))
                                if len(h_vals) > 1:
                                    seed_stds.append(np.std(h_vals, ddof=1))
                                a_sp.append(np.mean([float(r["AUSUC"]) for r in mr]))
                                z_sp.append(np.mean([float(r["ZSL_U"]) for r in mr]))
                            if not h_sp:
                                continue
                            w_std = f"{np.mean(seed_stds):.2f}" if seed_stds else "0.00"
                            cal = next(r["calibrated"] for r in sub if r["method"] == m)
                            lines.append(
                                f"| {m} | {cal} | {len(h_sp)}x{n_seeds_each} | "
                                f"{fmt_ms(s_sp)} | {fmt_ms(u_sp)} | {fmt_ms(h_sp)} | {w_std} | "
                                f"{fmt_ms(a_sp)} | {fmt_ms(z_sp)} |"
                            )
                        # Per-split breakdown for key methods
                        lines.append("\nPer-split H (%) breakdown (key methods):\n")
                        key_m = [
                            "VLM calibrated (g>=0)",
                            "GenFree Linear(seen)+Calib+Fusion",
                            "f-CLSWGAN-style (calibrated)",
                            "TF-VAEGAN-style (calibrated)",
                            "PCF-SPCGAN (orig)",
                            "PCF-SPCGAN (centered L_sp)",
                        ]
                        key_m = [m for m in key_m if m in methods]
                        lines.append("| Split | " + " | ".join(key_m) + " |")
                        lines.append("|---|" + "|".join(["---:"] * len(key_m)) + "|")
                        for sp in splits:
                            cells = []
                            for m in key_m:
                                mr = [float(r["H"]) for r in sub if r["method"] == m and r["split_name"] == sp]
                                cells.append(fmt_ms(mr) if mr else "-")
                            lines.append(f"| {sp} | " + " | ".join(cells) + " |")
                    lines.append("")

    # -----------------------------------------------------------------------
    # EXP 2: Structural Loss Deep Analysis & 10-Seed Constraint Ablation
    # -----------------------------------------------------------------------
    for ds, safe in [("AID", "aid"), ("NWPU-RESISC45", "nwpu_resisc45")]:
        p = REV / "exp2" / f"exp2_{safe}_report.json"
        if not p.exists():
            continue
        d = json.loads(p.read_text(encoding="utf-8"))
        lines.append(f"## Experiment 2 ({ds}): 10-Seed Structural Loss Analysis & Modality Gap\n")
        mg = d["modality_gap"]
        lines.append(
            f"- **CLIP Modality Gap**: text cross-class cos = `{mg['text_cross_class_cos_mean']:.3f} +/- {mg['text_cross_class_cos_std']:.3f}`, "
            f"real visual same-class cos = `{mg['real_vis_same_class_cos_mean']:.3f} +/- {mg['real_vis_same_class_cos_std']:.3f}` (vs text same-class = `1.000`), "
            f"real visual cross-class cos = `{mg['real_vis_cross_class_cos_mean']:.3f} +/- {mg['real_vis_cross_class_cos_std']:.3f}`, "
            f"text vs visual centroid Pearson r = `{mg['text_vs_real_centroid_pearson']:.3f}`, "
            f"cross-modal centroid-to-text cos = `{mg['cross_modal_centroid_to_text_cos_mean']:.3f}`.\n"
        )
        a4 = d["rm_anova_4orig"]
        a8 = d["rm_anova_all8"]
        lines.append(f"- **RM-ANOVA (4 orig variants)**: F={a4['F']:.2f}, eps_GG={a4['epsilon_GG']:.3f}, p_uncorr={a4['p_uncorrected']:.4g}, **p_GG={a4['p_GG']:.4g}**")
        lines.append(f"- **RM-ANOVA (all 8 variants)**: F={a8['F']:.2f}, eps_GG={a8['epsilon_GG']:.3f}, p_uncorr={a8['p_uncorrected']:.4g}, **p_GG={a8['p_GG']:.4g}**\n")
        lines.append("| Variant | S (%) | U (%) | H (%) | AUSUC (%) | Unseen intra-cos (real) | Unseen disp (real) | Unseen cent-align | Unseen logit gap (S-U) |")
        lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
        for sr in d["summary"]:
            vn = sr["variant"]
            gu = d["geometry_and_bias"][vn]["unseen"]
            lb = d["geometry_and_bias"][vn]["logit_bias"]
            lines.append(
                f"| {vn} | {sr['S_mean']:.2f}+/-{sr['S_std']:.2f} | {sr['U_mean']:.2f}+/-{sr['U_std']:.2f} | "
                f"{sr['H_mean']:.2f}+/-{sr['H_std']:.2f} | {sr['AUSUC_mean']:.2f}+/-{sr['AUSUC_std']:.2f} | "
                f"{gu['fake_intra_cos']:.3f} ({gu['real_intra_cos']:.3f}) | "
                f"{gu['fake_dispersion']:.3f} ({gu['real_dispersion']:.3f}) | "
                f"{gu['centroid_cos_to_real']:.3f} | {lb['unseen_logit_gap_seen_minus_unseen']:+.2f} |"
            )
        lines.append("\nPaired H comparisons vs WGAN-GP only (10 seeds, exact permutation + Holm-Bonferroni + 95% bootstrap CI):\n")
        lines.append("| Comparison | Diff (pp) | 95% Boot CI | Cohen dz | p_perm (exact) | p_perm (Holm) | p_Wilcoxon |")
        lines.append("|---|---:|---|---:|---:|---:|---:|")
        for pr in d["paired_H_vs_wgan"]:
            lines.append(
                f"| {pr['comparison']} | {pr['mean_diff']:+.2f} | [{pr['ci95_low']:+.2f}, {pr['ci95_high']:+.2f}] | "
                f"{pr['cohens_dz']:+.2f} | {pr['p_perm_exact']:.4g} | {pr['p_perm_holm']:.4g} | {pr['p_wilcoxon_exact']:.4g} |"
            )
        lines.append("\nBeta proxy-vs-official diagnostic:\n")
        lines.append("| beta | Proxy H (%) | Target S (%) | Target U (%) | Target H (%) |")
        lines.append("|---:|---:|---:|---:|---:|")
        for b in d["beta_proxy_vs_official"]:
            lines.append(f"| {b['beta']:.2f} | {b['proxy_H_mean']:.2f}+/-{b['proxy_H_std']:.2f} | {b['official_S_mean']:.2f} | {b['official_U_mean']:.2f} | {b['official_H_mean']:.2f}+/-{b['official_H_std']:.2f} |")
        lines.append("")

    # -----------------------------------------------------------------------
    # EXP 3: 10-Seed Key-Module Ablation
    # -----------------------------------------------------------------------
    p3 = REV / "exp3" / "exp3_full_report.json"
    if p3.exists():
        d3 = json.loads(p3.read_text(encoding="utf-8"))
        lines.append("## Experiment 3: 10-Seed Key-Module Ablation & Informative Reference Statistics\n")
        for ds, info in d3.items():
            lines.append(f"### {ds}\n")
            lines.append("| Variant | Mode | S (%) | U (%) | H (%) | AUSUC (%) |")
            lines.append("|---|---|---:|---:|---:|---:|")
            for sr in info["summary"]:
                lines.append(
                    f"| {sr['variant']} | {sr['mode']} | {sr['S_mean']:.2f}+/-{sr['S_std']:.2f} | "
                    f"{sr['U_mean']:.2f}+/-{sr['U_std']:.2f} | {sr['H_mean']:.2f}+/-{sr['H_std']:.2f} | "
                    f"{sr['AUSUC_mean']:.2f}+/-{sr['AUSUC_std']:.2f} |"
                )
            lines.append("\nPaired H comparisons vs GenFree Linear(seen)+Proxy (10 seeds):\n")
            lines.append("| Comparison | Diff (pp) | 95% Boot CI | Cohen dz | p_perm | p_Holm |")
            lines.append("|---|---:|---|---:|---:|---:|")
            for pr in info["paired_H_vs_GenFree_seen"]:
                if "PCF-SPCGAN" in pr["comparison"] or "centered" in pr["comparison"] or "CLIP" in pr["comparison"]:
                    lines.append(f"| {pr['comparison']} | {pr['mean_diff']:+.2f} | [{pr['ci95_low']:+.2f}, {pr['ci95_high']:+.2f}] | {pr['cohens_dz']:+.2f} | {pr['p_perm_exact']:.4g} | {pr['p_perm_holm']:.4g} |")
            lines.append("")

    # -----------------------------------------------------------------------
    # EXP 4: Proxy Transferability, Separate Gammas, Temperature T
    # -----------------------------------------------------------------------
    p4 = REV / "exp4" / "exp4_full_report.json"
    if p4.exists():
        d4 = json.loads(p4.read_text(encoding="utf-8"))
        lines.append("## Experiment 4: Proxy Transferability, Separate Gammas & Temperature T\n")
        for ds, info in d4.items():
            tr = info["transferability"]
            sd = info["shared_vs_decoupled_T007"]
            lines.append(f"### {ds}\n")
            lines.append(
                f"- **Transferability**: Spearman rho = `{tr['spearman_rho']:.4f}`, Pearson r = `{tr['pearson_r']:.4f}`, "
                f"Proxy-selected `({tr['proxy_selected']['gamma']}, {tr['proxy_selected']['eta']})` -> Target H = `{tr['proxy_selected']['target_H_mean']:.2f}%`, "
                f"Oracle `({tr['oracle_best']['gamma']}, {tr['oracle_best']['eta']})` -> Target H = `{tr['oracle_best']['target_H_mean']:.2f}%`, "
                f"**Regret = `{tr['regret_H']:.2f}` pp**.\n"
            )
            lines.append(
                f"- **Shared vs Decoupled (T=0.07)**: Shared `({sd['shared_gamma']}, {sd['shared_eta']})` -> "
                f"S={sd['shared_S_mean']:.2f}, U={sd['shared_U_mean']:.2f}, H={sd['shared_H_mean']:.2f}+/-{sd['shared_H_std']:.2f}; "
                f"Decoupled `(gc={sd['decoupled_gc']}, gp={sd['decoupled_gp']}, eta={sd['decoupled_eta']})` -> "
                f"S={sd['decoupled_S_mean']:.2f}, U={sd['decoupled_U_mean']:.2f}, H={sd['decoupled_H_mean']:.2f}+/-{sd['decoupled_H_std']:.2f} "
                f"(diff={sd['mean_diff']:+.2f} pp, 95% CI [{sd['ci95_low']:+.2f}, {sd['ci95_high']:+.2f}], p_perm={sd['p_perm_exact']:.4g}).\n"
            )
            lines.append("| T | Shared (g, eta) | Shared H (%) | Decoupled (gc, gp, eta) | Decoupled H (%) |")
            lines.append("|---:|---|---:|---|---:|")
            for t in info["temperature_sweep"]:
                lines.append(
                    f"| {t['T']:.2f} | ({t['shared_gamma']:.2f}, {t['shared_eta']:.2f}) | {t['shared_target_H_mean']:.2f}+/-{t['shared_target_H_std']:.2f} | "
                    f"({t['dec_gc']:.2f}, {t['dec_gp']:.2f}, {t['dec_eta']:.2f}) | {t['dec_target_H_mean']:.2f}+/-{t['dec_target_H_std']:.2f} |"
                )
            lines.append("")

    # -----------------------------------------------------------------------
    # EXP 5: Sensitivity & Timing
    # -----------------------------------------------------------------------
    p5 = REV / "exp5" / "exp5_sensitivity_report.json"
    if p5.exists():
        d5 = json.loads(p5.read_text(encoding="utf-8"))
        lines.append(f"## Experiment 5: Hyperparameter Sensitivity & Runtime ({d5['device_name']}, PyTorch {d5['torch_version']}, CUDA {d5['cuda_version']})\n")
        for ds, info in d5["datasets"].items():
            lines.append(f"### {ds} (1-seed train={info['single_run_train_sec']:.2f}s, inference={info['inference_ms']:.2f}ms)\n")
            lines.append("| (N_syn^s, N_syn^u) | S (%) | U (%) | H (%) | AUSUC (%) |")
            lines.append("|---|---:|---:|---:|---:|")
            for r in info["pseudo_feature_ratio"]:
                lines.append(f"| ({r['fake_seen']}, {r['fake_unseen']}) | {r['S_mean']:.2f} | {r['U_mean']:.2f} | {r['H_mean']:.2f}+/-{r['H_std']:.2f} | {r['AUSUC_mean']:.2f} |")
            lines.append("\n| alpha | H (%) | AUSUC (%) |  | tau_con | H (%) | AUSUC (%) |")
            lines.append("|---:|---:|---:|---|---:|---:|---:|")
            a_list = info["alpha_sensitivity"]
            t_list = info["tau_sensitivity"]
            for i in range(max(len(a_list), len(t_list))):
                al = f"{a_list[i]['alpha']:.1f} | {a_list[i]['H_mean']:.2f}+/-{a_list[i]['H_std']:.2f} | {a_list[i]['AUSUC_mean']:.2f}" if i < len(a_list) else " | | "
                tl = f"{t_list[i]['tau_con']:.2f} | {t_list[i]['H_mean']:.2f}+/-{t_list[i]['H_std']:.2f} | {t_list[i]['AUSUC_mean']:.2f}" if i < len(t_list) else " | | "
                lines.append(f"| {al} | | {tl} |")
            lines.append("")

    # -----------------------------------------------------------------------
    # EXP 6: Prompt Sensitivity
    # -----------------------------------------------------------------------
    p6 = REV / "exp6" / "exp6_prompt_report.json"
    if p6.exists():
        d6 = json.loads(p6.read_text(encoding="utf-8"))
        lines.append("## Experiment 6: Prompt & Description Sensitivity\n")
        for key, pmap in d6.items():
            lines.append(f"### {key}\n")
            lines.append("| Prompt Set | VLM Calib H (%) | GenFree(seen)+Fusion H (%) | PCF-SPCGAN(orig) H (%) | PCF-SPCGAN(centered) H (%) | PCF(orig) AUSUC (%) |")
            lines.append("|---|---:|---:|---:|---:|---:|")
            for pk, v in pmap.items():
                lines.append(
                    f"| {pk} | {v['vlm_calibrated']['H']:.2f} | {v['genfree_seenonly']['H_mean']:.2f}+/-{v['genfree_seenonly']['H_std']:.2f} | "
                    f"{v['pcf_orig']['H_mean']:.2f}+/-{v['pcf_orig']['H_std']:.2f} | "
                    f"{v['pcf_centered']['H_mean']:.2f}+/-{v['pcf_centered']['H_std']:.2f} | "
                    f"{v['pcf_orig']['AUSUC_mean']:.2f} |"
                )
            lines.append("")

    # -----------------------------------------------------------------------
    # EXP 7: 10-Seed Class-Wise & Confusions
    # -----------------------------------------------------------------------
    p7 = REV / "exp7" / "exp7_diagnostics_10seed.json"
    if p7.exists():
        d7 = json.loads(p7.read_text(encoding="utf-8"))
        lines.append("## Experiment 7: 10-Seed Per-Class Accuracy & Top Confusions\n")
        for ds, info in d7.items():
            lines.append(f"### {ds}\n")
            unseen_s = sorted([r for r in info["per_class_10seed"] if r["split"] == "unseen"], key=lambda x: x["acc_mean"])
            seen_s = sorted([r for r in info["per_class_10seed"] if r["split"] == "seen"], key=lambda x: x["acc_mean"])
            lines.append("**Lowest unseen classes (10-seed mean +/- std):** " + ", ".join(f"{r['class_name']} ({r['acc_mean']:.1f}+/-{r['acc_std']:.1f}%)" for r in unseen_s[:6]))
            lines.append("\n**Lowest seen classes (10-seed mean +/- std):** " + ", ".join(f"{r['class_name']} ({r['acc_mean']:.1f}+/-{r['acc_std']:.1f}%)" for r in seen_s[:6]))
            lines.append("\n| True Class (Split) | Predicted Class (Split) | Rate (%, 10-seed mean+/-std) |")
            lines.append("|---|---|---:|")
            for tc in info["top_confusions_10seed"][:10]:
                lines.append(f"| {tc['true_class']} ({tc['true_split']}) | {tc['pred_class']} ({tc['pred_split']}) | {tc['rate_mean']:.1f} +/- {tc['rate_std']:.1f} |")
            lines.append("")

    OUT_MD.write_text("\n".join(lines), encoding="utf-8")
    print(f"Wrote {OUT_MD} ({len(lines)} lines)")


if __name__ == "__main__":
    main()
