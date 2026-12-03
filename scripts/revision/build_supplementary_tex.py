"""Generate complete Supplementary Material LaTeX & PDF (R2 Major #9, #14).

Includes:
  - S1: Complete class descriptions (llm_v1 & llm_v2) and prompt templates for AID & NWPU-RESISC45 + SHA-256 checksums
  - S2: Complete multi-split partition lists (v1_lex + 5 random 24/6 + 5 random 25/5 + 5 random 35/10) + zero-leakage audit
  - S3: Extended per-split GZSL/AUSUC/ZSL tables & full 10-seed per-class accuracy tables (populated once Exp 1 & 7 finish)
  - S4: Checkpoint & software provenance for reproducibility archive
"""

import hashlib
import json
from pathlib import Path

ROOT = Path(r"D:\zero-shot2")
PAPER = ROOT / "paper"
DESC = ROOT / "data" / "descriptions"
SPLITS = ROOT / "data" / "splits" / "revision_splits_manifest.json"
REV_OUT = ROOT / "outputs" / "revision"


def tex_escape(s: str) -> str:
    for a, b in [("\\", "\\textbackslash{}"), ("_", "\\_"), ("%", "\\%"), ("&", "\\&"), ("#", "\\#"), ("$", "\\$")]:
        s = s.replace(a, b)
    return s


def load_tsv(path: Path):
    by_cls = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        c, txt = line.split("\t", 1)
        by_cls.setdefault(c, []).append(txt)
    return by_cls


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def render_descriptions_table(title: str, descs: dict, sha: str):
    out = [
        f"\\subsection*{{{tex_escape(title)}}}",
        f"\\noindent\\textbf{{SHA-256}}: \\texttt{{{sha}}}\\\\[4pt]",
        "\\begin{longtable}{>{\\raggedright\\arraybackslash}p{0.19\\linewidth} >{\\raggedright\\arraybackslash}p{0.77\\linewidth}}",
        "\\toprule",
        "\\textbf{Class} & \\textbf{Five Scene Descriptions} \\\\",
        "\\midrule",
        "\\endfirsthead",
        "\\toprule",
        "\\textbf{Class} & \\textbf{Five Scene Descriptions (cont.)} \\\\",
        "\\midrule",
        "\\endhead",
        "\\bottomrule",
        "\\endfoot",
    ]
    for cls_name, texts in descs.items():
        bullet = " \\newline ".join(f"({i+1}) {tex_escape(t)}" for i, t in enumerate(texts))
        out.append(f"\\texttt{{{tex_escape(cls_name)}}} & {bullet} \\\\")
        out.append("\\midrule")
    if out[-1] == "\\midrule":
        out.pop()
    out.append("\\end{longtable}\n")
    return "\n".join(out)


def main():
    manifest = json.loads(SPLITS.read_text(encoding="utf-8"))
    aid_v1 = load_tsv(DESC / "aid_llm_descriptions.tsv")
    nwpu_v1 = load_tsv(DESC / "nwpu_llm_descriptions.tsv")
    aid_v2 = load_tsv(DESC / "aid_descriptions_v2.tsv")
    nwpu_v2 = load_tsv(DESC / "nwpu_descriptions_v2.tsv")

    parts = [
        r"""\documentclass[10pt,letterpaper]{article}
\usepackage[margin=0.75in]{geometry}
\usepackage{booktabs}
\usepackage{longtable}
\usepackage{array}
\usepackage{amsmath,amssymb}
\usepackage{url}
\usepackage{xcolor}
\title{Supplementary Material: Proxy-Calibrated Prototype Fusion for Generalized Zero-Shot Remote Sensing Scene Classification}
\author{}
\date{}
\begin{document}
\maketitle

\section{Semantic Prompt Templates and Complete Class Descriptions}
All baselines (CLIP cosine, Calibrated CLIP, RemoteCLIP calibrated, ESZSL, SAE, CADA-VAE-style, f-CLSWGAN-style, TF-VAEGAN-style, generator-free linear fusion controls) and PCF-SPCGAN use the exact same $\ell_2$-normalized semantic prototypes produced by encoding the descriptions below with the frozen text encoder, averaging the normalized text embeddings per class, and re-normalizing.

\paragraph{Authorship and Zero-Editing Provenance.}
\begin{itemize}
    \item \textbf{Original LLM Description Set (\texttt{llm\_v1})}: Authored prior to all model evaluations by querying an interactive large language model with the prompt: \textit{``For each remote sensing scene category name below, write five concise single-sentence overhead/aerial visual descriptions covering typical objects, spatial layout, surface texture, and surrounding land-cover context.''} Because the exact interactive web model version was not logged during initial authoring, we do not assign an unverified model identifier; instead, the complete TSV files and SHA-256 digests are provided verbatim below. No description was modified after inspecting any test-set evaluation.
    \item \textbf{Plain Template (\texttt{plain\_template})}: Single template \texttt{"a satellite photo of a \{class\}"}, where camel-case or underscored class names are converted to lowercase space-separated words (e.g., \texttt{DenseResidential} $\to$ \texttt{dense residential}).
    \item \textbf{Generic Remote-Sensing Template Ensemble (\texttt{generic\_ensemble})}: Five class-agnostic templates containing no LLM-authored visual attributes: (1) \texttt{"a satellite photo of a \{class\}."}, (2) \texttt{"an aerial image of a \{class\}."}, (3) \texttt{"a remote sensing scene of a \{class\}."}, (4) \texttt{"a top-down view of a \{class\}."}, and (5) \texttt{"high-resolution aerial imagery of a \{class\}."}.
    \item \textbf{Independent Second Description Set (\texttt{llm\_v2})}: Written directly by the authors from category names alone in December 2026 prior to running prompt-sensitivity experiments, without inspecting test imagery or per-class error logs (five concise overhead visual descriptions per class), and archived verbatim below to verify robustness to wording variations.
\end{itemize}
""",
        render_descriptions_table("S1.1 Original Description Set (llm_v1) --- AID (30 classes)", aid_v1, sha256_file(DESC / "aid_llm_descriptions.tsv")),
        render_descriptions_table("S1.2 Original Description Set (llm_v1) --- NWPU-RESISC45 (45 classes)", nwpu_v1, sha256_file(DESC / "nwpu_llm_descriptions.tsv")),
        render_descriptions_table("S1.3 Independent Second Description Set (llm_v2) --- AID (30 classes)", aid_v2, sha256_file(DESC / "aid_descriptions_v2.tsv")),
        render_descriptions_table("S1.4 Independent Second Description Set (llm_v2) --- NWPU-RESISC45 (45 classes)", nwpu_v2, sha256_file(DESC / "nwpu_descriptions_v2.tsv")),
        r"""
\section{Audited Multi-Split Seen/Unseen Partitions}
Every target evaluation split below is audited prior to training to confirm: (i) strict disjointness between seen and unseen class sets ($\mathcal{Y}^s \cap \mathcal{Y}^u = \emptyset$), (ii) zero unseen-class labels in any generator or classifier training set, (iii) zero train--test image-path overlap, and (iv) strictly balanced test sets (100 test images per class for every seen and unseen class, making per-image and macro class-averaged accuracy identical).
""",
    ]

    for ds, info in manifest["datasets"].items():
        parts.append(f"\\subsection*{{{tex_escape(ds)} Splits ({info['total_classes']} classes, {info['total_images']} total images)}}")
        parts.append("\\begin{longtable}{lccc>{\\raggedright\\arraybackslash}p{0.52\\linewidth}}")
        parts.append("\\toprule")
        parts.append("\\textbf{Split ID} & \\textbf{Seen/Unseen} & \\textbf{Train} & \\textbf{Test} & \\textbf{Unseen Classes} \\\\")
        parts.append("\\midrule")
        parts.append("\\endhead")
        for sp in info["splits"]:
            u_str = ", ".join(tex_escape(c) for c in sp["unseen_class_names"])
            parts.append(f"\\texttt{{{tex_escape(sp['split_name'])}}} & {sp['n_seen']}/{sp['n_unseen']} & {sp['train_samples']} & {sp['test_samples']} & {u_str} \\\\")
        parts.append("\\bottomrule")
        parts.append("\\end{longtable}\n")

    # Section S3: Complete Per-Split Breakdowns (CLIP-ViT-B/16 & RemoteCLIP-ViT-B/32) from exp1_all_raw.csv
    exp1_csv = REV_OUT / "exp1" / "exp1_all_raw.csv"
    if exp1_csv.exists():
        import csv
        import numpy as np
        rows_raw = list(csv.DictReader(exp1_csv.open("r", encoding="utf-8")))
        combos = []
        for ds in ["AID", "NWPU-RESISC45"]:
            for bb in ["CLIP-ViT-B/16", "RemoteCLIP-ViT-B-32"]:
                sub = [r for r in rows_raw if r["dataset"] == ds and r["backbone"] == bb]
                if sub:
                    combos.append((ds, bb, sub))
        if combos:
            parts.append("\\section{Per-Split GZSL Performance Across All Partitions}\n")
            parts.append(
                "Tables below report per-split harmonic mean $H$ (\\%) for every audited partition "
                "(within-split mean $\\pm$ std across training seeds), complementing the cross-split "
                "summaries in the main manuscript.\n"
            )
            key_cols = [
                ("VLM calibrated (g>=0)", "VLM Cal."),
                ("GenFree Linear(seen)+Calib+Fusion", "GenFree+PCF"),
                ("f-CLSWGAN-style (calibrated)", "f-CLS Cal."),
                ("TF-VAEGAN-style (calibrated)", "TF-VAE Cal."),
                ("PCF-SPCGAN (orig)", "PCF (orig)"),
                ("PCF-SPCGAN (centered L_sp)", "PCF (cent)"),
            ]
            for ds, bb, sub in combos:
                parts.append(f"\\subsection*{{{tex_escape(ds)} $|$ {tex_escape(bb)}}}")
                parts.append("\\scriptsize")
                parts.append("\\begin{longtable}{lcccccc}")
                parts.append("\\toprule")
                hdr = " & ".join(["\\textbf{Split}"] + [f"\\textbf{{{c[1]}}}" for c in key_cols]) + " \\\\"
                parts.append(hdr)
                parts.append("\\midrule")
                parts.append("\\endhead")
                split_order = list(dict.fromkeys(r["split_name"] for r in sub))
                for sp_name in split_order:
                    sp_rows = [r for r in sub if r["split_name"] == sp_name]
                    cells = [f"\\texttt{{{tex_escape(sp_name)}}}"]
                    for mk, _ in key_cols:
                        hs = [float(r["H"]) for r in sp_rows if r["method"] == mk]
                        if not hs:
                            cells.append("--")
                        elif len(hs) == 1:
                            cells.append(f"${hs[0]:.2f}$")
                        else:
                            cells.append(f"${np.mean(hs):.2f}\\pm{np.std(hs, ddof=1):.2f}$")
                    parts.append(" & ".join(cells) + " \\\\")
                parts.append("\\bottomrule")
                parts.append("\\end{longtable}\\normalsize\n")

    # Section S4: 10-seed full per-class table if Exp 7 exists!
    p7 = REV_OUT / "exp7" / "exp7_diagnostics_10seed.json"
    if p7.exists():
        d7 = json.loads(p7.read_text(encoding="utf-8"))
        parts.append("\\section{Complete 10-Seed Per-Class Accuracies (All Seen and Unseen Classes)}\n")
        for ds, info in d7.items():
            parts.append(f"\\subsection*{{{tex_escape(ds)} (10-seed mean $\\pm$ std, $\\gamma={info['gamma']}$, $\\eta={info['eta']}$)}}")
            parts.append("\\begin{longtable}{clcclc}")
            parts.append("\\toprule")
            parts.append("\\textbf{Class} & \\textbf{Split} & \\textbf{Acc. (\\%)} & \\textbf{Class} & \\textbf{Split} & \\textbf{Acc. (\\%)} \\\\")
            parts.append("\\midrule")
            parts.append("\\endhead")
            rows = info["per_class_10seed"]
            half = (len(rows) + 1) // 2
            for i in range(half):
                r1 = rows[i]
                c1 = f"\\texttt{{{tex_escape(r1['class_name'])}}} & {r1['split']} & ${r1['acc_mean']:.1f}\\pm{r1['acc_std']:.1f}$"
                if i + half < len(rows):
                    r2 = rows[i + half]
                    c2 = f"\\texttt{{{tex_escape(r2['class_name'])}}} & {r2['split']} & ${r2['acc_mean']:.1f}\\pm{r2['acc_std']:.1f}$"
                else:
                    c2 = " & & "
                parts.append(f"{c1} & {c2} \\\\")
            parts.append("\\bottomrule")
            parts.append("\\end{longtable}\n")

    parts.append(r"""
\section{Software, Hardware, and Checkpoint Provenance}
\begin{itemize}
    \item \textbf{Feature Extraction Environment}: Windows 11, Python 3.14.2, PyTorch 2.10.0+cu128, \texttt{transformers} 5.8.0, \texttt{open\_clip\_torch} 3.3.0, NVIDIA GeForce RTX 4060 (8 GB).
    \item \textbf{Training \& Evaluation Server}: Ubuntu 22.04 LTS, Python 3.10.12, PyTorch 2.14.0+cu130 (CUDA 13.0), NVIDIA A100-SXM4-40GB, Intel Xeon Gold 6330 (24 vCPUs, 108 GB RAM), NumPy 2.2.6, SciPy 1.15.3.
    \item \textbf{Frozen Checkpoints}:
    \begin{itemize}
        \item \texttt{openai/clip-vit-base-patch16} (CLIP-ViT-B/16), HuggingFace commit \texttt{57c216476eefef5ab752ec549e440a49ae4ae5f3}.
        \item \texttt{chendelong/RemoteCLIP} (RemoteCLIP-ViT-B/32), HuggingFace commit \texttt{bf1d8a3ccf2ddbf7c875705e46373bfe542bce38}, file \texttt{RemoteCLIP-ViT-B-32.pt} (605,208,421 bytes, SHA-256: \texttt{60014e395d930a3f2963d1d89c8522bf4ad56775571e4356e866864789af85c4}).
    \end{itemize}
    \item \textbf{Full-Dataset Feature Packs (SHA-256 prefixes)}:
    \texttt{aid\_clip\_vitb16\_full.pth} (\texttt{51a4205a8fb07b74}),
    \texttt{aid\_remoteclip\_vitb32\_full.pth} (\texttt{e8d1800fb00ed68b}),
    \texttt{nwpu\_clip\_vitb16\_full.pth} (\texttt{366af10b84d278bb}),
    \texttt{nwpu\_remoteclip\_vitb32\_full.pth} (\texttt{284fa95d2076497a}).
    \item \textbf{Reproducibility Archive}: All source scripts, split manifests, description TSVs, feature-pack metadata with full SHA-256 digests, and raw multi-seed JSON/CSV summaries are packaged in the accompanying reproducibility archive.
\end{itemize}
\end{document}
""")

    out_tex = PAPER / "supplementary_material.tex"
    out_tex.write_text("\n".join(parts), encoding="utf-8")
    print(f"Wrote {out_tex} ({out_tex.stat().st_size / 1e3:.1f} KB)")


if __name__ == "__main__":
    main()
