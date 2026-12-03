"""Apply all verified pre-submission audit fixes to main_geocarto_revised_master.tex."""

from pathlib import Path
import re

TEX_PATH = Path(r"D:\zero-shot2\paper\main_geocarto_revised_master.tex")


def replace_exact(text: str, old: str, new: str, label: str) -> str:
    cnt = text.count(old)
    assert cnt == 1, f"[{label}] Expected 1 match, got {cnt}. First 120 chars of target:\n{old[:120]}"
    print(f"  [OK] {label}")
    return text.replace(old, new, 1)


def main():
    raw = TEX_PATH.read_text(encoding="utf-8")
    had_crlf = "\r\n" in raw
    text = raw.replace("\r\n", "\n")

    # ------------------------------------------------------------------
    # 1. Abstract: tightened (~215 words), exact gain intervals, Holm p,
    #    explicit separation of PCF vs WGAN-GP synthesis vs SPC regularizers
    # ------------------------------------------------------------------
    old_abs = r"""\begin{abstract}
Generalized zero-shot remote sensing scene classification (GZSRSSC) requires classifying both seen and unseen land-cover categories without access to target unseen images or test labels during training or model selection. We present \rev{Proxy-Calibrated Prototype Fusion with a Structure-Preserving Contrastive Generative Adversarial Network (\ours)}, \rev{an unseen-label-free GZSRSSC framework operating in frozen vision--language embedding spaces}. The framework couples semantic-conditioned WGAN-GP feature generation with an inference-time decision layer---\rev{Proxy-Calibrated Prototype Fusion (\pcf)}---that applies calibrated stacking to seen logits from both a learned feature classifier and a frozen text-prototype branch before convex probability fusion. All decision parameters ($\gamma,\eta$) and training weights ($\lambda_{\mathrm{con}}$) are selected exclusively on disjoint seen-only proxy splits over a unified grid without touching target unseen images or labels. \rev{We conduct comprehensive multi-split evaluations on AID (11 audited partitions across 24/6 and 25/5 splits) and NWPU-RESISC45 (6 audited partitions across 35/10 splits) using both CLIP-ViT-B/16 and RemoteCLIP-ViT-B/32, reporting harmonic mean $H$, threshold-free Area Under the Seen--Unseen accuracy Curve (AUSUC), and conventional unseen-only zero-shot accuracy alongside fairly proxy-calibrated baselines and generator-free controls. On CLIP-ViT-B/16 across five random splits, \ours attains $H = 82.87\pm4.84\%$ (AUSUC $82.46\%$) on AID 24/6 and $78.56\pm4.93\%$ (AUSUC $78.95\%$) on NWPU-RESISC45 35/10, outperforming proxy-calibrated CLIP ($67.98\%$ and $65.60\%$) and proxy-calibrated generative baselines (best $69.37\%$ and $71.87\%$) by $+6.7$ to $+14.9$ percentage points.
On RemoteCLIP-ViT-B/32 across the same five random splits, \ours reaches $H = 92.96\pm1.31\%$ (orig.) / $93.46\pm1.47\%$ (centered) on AID 24/6 ($95.06\pm1.16\%$ on AID 25/5) and $80.71\pm1.37\%$ on NWPU-RESISC45 35/10, surpassing proxy-calibrated RemoteCLIP ($85.61\%$ and $64.32\%$) by $+7.4$ to $+16.4$ points.
Crucially, generator-free controls isolate the two complementary mechanisms: \pcf is the dominant driver of GZSL accuracy ($+12.1$ to $+15.4$ percentage points over calibrated CLIP and $+18$ to $+26$ points in AUSUC across classifiers), whereas semantic-conditioned feature synthesis and its generator regularizers exhibit dataset-dependent effects---yielding statistically significant additional gains over generator-free \pcf on finer-grained 45-class NWPU-RESISC45 ($+2.85$ points in $H$ and $+4.49$ points in AUSUC on the lexicographic split, exact permutation $p=0.0020$) while remaining comparable to generator-free \pcf on smaller 30-class AID.}
\end{abstract}"""

    new_abs = r"""\begin{abstract}
Generalized zero-shot remote sensing scene classification (GZSRSSC) requires classifying both seen and unseen land-cover categories without accessing target unseen images or test labels during training or model selection. We present \rev{Proxy-Calibrated Prototype Fusion with a Structure-Preserving Contrastive Generative Adversarial Network (\ours)}, \rev{an unseen-label-free framework operating in frozen vision--language embedding spaces}. The framework combines semantic-conditioned WGAN-GP feature synthesis with \rev{Proxy-Calibrated Prototype Fusion (\pcf)}, an inference-time decision layer that applies calibrated stacking to seen logits from both a visual-feature classifier and a frozen text-prototype branch prior to convex probability fusion, selecting all calibration and fusion parameters on disjoint seen-only proxy splits. \rev{Across 17 audited partitions on AID (24/6 and 25/5) and NWPU-RESISC45 (35/10) using both CLIP-ViT-B/16 and RemoteCLIP-ViT-B/32, \ours reaches five-split harmonic means of $H = 82.87\pm4.84\%$ (AID 24/6) and $78.56\pm4.93\%$ (NWPU 35/10) on CLIP-ViT-B/16---outperforming proxy-calibrated CLIP ($67.98\%$, $65.60\%$) and calibrated single-branch generative baselines ($\le 69.37\%$, $71.87\%$) by $+6.7$ to $+14.9$ percentage points---and $92.96$--$93.46\%$ (AID 24/6) and $80.71\pm1.37\%$ (NWPU 35/10) on RemoteCLIP-ViT-B/32 ($+7.4$ to $+16.4$ points over calibrated RemoteCLIP). Generator-free controls isolate three distinct effects: \pcf drives the largest gains everywhere; WGAN-GP feature synthesis adds significant gains over generator-free \pcf on finer-grained 45-class NWPU-RESISC45 ($+2.85$ points in $H$ and $+4.49$ in AUSUC on the lexicographic split, $p_{\mathrm{perm}}=0.0020$, $p_{\mathrm{Holm}}=0.0156$; $+2.27$ to $+2.56$ points across random splits) while matching generator-free \pcf on 30-class AID; and structural/contrastive generator regularizers are dataset- and split-dependent rather than universally beneficial.}
\end{abstract}"""
    text = replace_exact(text, old_abs, new_abs, "1. Abstract")

    # ------------------------------------------------------------------
    # 2. Intro line 126: clarify "on the 24/6 and 35/10 benchmarks"
    # ------------------------------------------------------------------
    old_intro = r"causing uncalibrated generative classifiers to achieve $>93\%$ seen accuracy while collapsing to $\le 29\%$ unseen accuracy.}"
    new_intro = r"causing uncalibrated generative classifiers to achieve $>93\%$ seen accuracy while collapsing to $\le 29\%$ unseen accuracy on the 24/6 and 35/10 benchmarks.}"
    text = replace_exact(text, old_intro, new_intro, "2. Intro <=29% scope")

    # ------------------------------------------------------------------
    # 3. Sec. 2.3: Contrast PCF with WiSE-FT and Tip-Adapter (Audit 4.1)
    # ------------------------------------------------------------------
    old_sec23 = r"In parallel, prompt learning adapts CLIP-like models by optimizing continuous context vectors (CoOp~\cite{coop}, CoCoOp~\cite{cocoop}, MaPLe~\cite{maple}) or visual--semantic prompt collaboration for GZSL~\cite{vspc}. These advances motivate our separation of three orthogonal factors: frozen encoder quality, textual prompt wording, and seen-only proxy-calibrated decision fusion."
    new_sec23 = r"In parallel, prompt learning adapts CLIP-like models by optimizing continuous context vectors (CoOp~\cite{coop}, CoCoOp~\cite{cocoop}, MaPLe~\cite{maple}) or visual--semantic prompt collaboration for GZSL~\cite{vspc}. \rev{Closest to our decision-level combination are CLIP adaptation ensembles that blend zero-shot text predictions with learned or cached visual classifiers, such as WiSE-FT~\cite{wiseft} (weight- and output-space ensembling of zero-shot and fine-tuned models) and Tip-Adapter~\cite{tipadapter} (residual logit fusion with a few-shot cache). However, those methods target closed-set robustness or few-shot adaptation where test categories have labeled visual support and do not address seen-versus-unseen logit dominance. In contrast, \pcf explicitly targets GZSL by applying calibrated stacking to seen-class logits on \emph{both} the visual-feature classifier and frozen text-prototype branches prior to convex probability fusion, and selects $(\gamma,\eta)$ strictly on disjoint seen-only proxy splits without target unseen data.} These advances motivate our separation of three orthogonal factors: frozen encoder quality, textual prompt wording, and seen-only proxy-calibrated decision fusion."
    text = replace_exact(text, old_sec23, new_sec23, "3. Sec 2.3 WiSE-FT & Tip-Adapter")

    # ------------------------------------------------------------------
    # 4. Sec. 3.7: Exact 16x14=224 unified grid & exact baseline grids
    # ------------------------------------------------------------------
    old_grid = r"""\begin{align}
    \gamma &\in \{0.0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 1.75, 2.0, 2.5, 3.0, 3.5, 4.0, 5.0\}, \nonumber \\
    \eta &\in \{0.0, 0.25, 0.5, 0.6, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95, 1.0\}.
\end{align}
For single-branch baselines whose logits live on different numerical scales, the exact same disjoint seen-only proxy protocol selects each baseline's calibration margin $\gamma$ over an extended scale-appropriate grid: $\gamma\in[-0.15,0.15]$ (and non-negative $[0,0.15]$) for VLM cosine similarity, $\gamma\in[0,2.0]$ for ESZSL and SAE, and $\gamma\in[0,8.0]$ for single-branch generative classifiers (f-CLSWGAN-style, TF-VAEGAN-style, CADA-VAE-style)."""

    new_grid = r"""\begin{align}
    \gamma &\in \{0.0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 1.75, 2.0, 2.25, 2.5, 2.75, 3.0, 3.5, 4.0, 5.0\}, \nonumber \\
    \eta &\in \{0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95, 1.0\},
\end{align}
yielding $16\times 14 = 224$ joint operating points. For single-branch baselines whose logits live on different numerical scales, the exact same disjoint seen-only proxy protocol selects each baseline's calibration margin $\gamma$ over an extended scale-appropriate grid: $\gamma\in[-0.05,0.20]$ (and non-negative $[0,0.20]$) for VLM cosine similarity and SAE, $\gamma\in[-0.4,1.5]$ for ESZSL, $\gamma\in[0,12.0]$ for single-branch generative classifiers (f-CLSWGAN-style, TF-VAEGAN-style, CADA-VAE-style), and $\gamma\in[-1.0,4.0]$ for seen-only linear controls (\texttt{GenFree Linear(seen)+\pcf})."""
    text = replace_exact(text, old_grid, new_grid, "4. Sec 3.7 exact 224-point grid & baseline grids")

    # ------------------------------------------------------------------
    # 5. Sec. 4.2 & Table 1: Protocol-refinement disclosure + alignment fix
    # ------------------------------------------------------------------
    old_sec42 = r"""All visual features and semantic prototypes are $d=512$ $\ell_2$-normalized vectors. Table~\ref{tab:hparams} enumerates every hyperparameter, its value, and its selection provenance (fixed \emph{a priori}, adopted from cited implementations, or selected exclusively on seen-only proxy splits). \rev{No hyperparameter in Table~\ref{tab:hparams} was selected after inspecting target test-set accuracy; all post-hoc sweeps in Sections~\ref{sec:calib_diag}--\ref{sec:sensitivity} are explicitly reported as post-hoc diagnostics.}

\begin{table}[H]
\centering
\caption{\rev{Complete hyperparameter provenance for \ours. No target unseen images or test labels are used to select any parameter below.}}
\label{tab:hparams}
\scriptsize
\setlength{\tabcolsep}{3.5pt}
\resizebox{\linewidth}{!}{%
\begin{tabular}{>{\revcol}l>{\revcol}l>{\revcol}l>{\revcol}p{0.39\linewidth}}"""

    new_sec42 = r"""All visual features and semantic prototypes are $d=512$ $\ell_2$-normalized vectors. Table~\ref{tab:hparams} enumerates every hyperparameter, its value, and its selection provenance (fixed \emph{a priori}, adopted from cited implementations, or selected exclusively on seen-only proxy splits). \rev{We explicitly disclose our protocol refinement history: the disjoint 20\% seen-image proxy validation holdout, the unified $[0,5.0]\times[0,1.0]$ search grid, and the independent \texttt{llm\_v2} prompt set were adopted during manuscript revision to eliminate boundary saturation and test wording robustness; once finalized, every reported parameter in Table~\ref{tab:hparams} was fixed \emph{a priori} or selected exclusively on seen-only proxy splits without consulting target unseen images or test labels. All remaining sweeps in Sections~\ref{sec:calib_diag}--\ref{sec:sensitivity} are explicitly marked as post-hoc diagnostics.}

\begin{table}[H]
\centering
\caption{\rev{Complete hyperparameter provenance for \ours. Once the protocol was finalized, no target unseen images or test labels participated in selecting any parameter below.}}
\label{tab:hparams}
\scriptsize
\setlength{\tabcolsep}{3.5pt}
\resizebox{\linewidth}{!}{%
\begin{tabular}{>{\revcol}l>{\revcol}l>{\revcol}l>{\raggedright\arraybackslash\leavevmode\revcol}p{0.39\linewidth}}"""
    text = replace_exact(text, old_sec42, new_sec42, "5. Sec 4.2 disclosure + Table 1 column-4 alignment fix")

    # ------------------------------------------------------------------
    # 6. Table 2 (AID): Better legibility, full AID 25/5 baselines, footnotes
    # ------------------------------------------------------------------
    old_tab2 = r"""\begin{table*}[htbp]
\centering
\caption{\rev{CLIP-ViT-B/16 GZSL comparison on AID across 5 random 24/6 splits (mean$\pm$std across splits; Seed $\sigma_H$ is mean within-split seed std), 5 random 25/5 splits, and the 10-seed \texttt{v1\_lex} 24/6 split. All methods share identical semantic prototypes. \texttt{Calib.} indicates seen-only proxy calibration.}}
\label{tab:main_aid}
\scriptsize
\setlength{\tabcolsep}{2.4pt}
\resizebox{\linewidth}{!}{%
\begin{tabular}{>{\revcol}l>{\revcol}c>{\revcol}c>{\revcol}c>{\revcol}c>{\revcol}c>{\revcol}c>{\revcol}c>{\revcol}c}
\toprule
Method & Calib. & Splits$\times$Seeds & $S$ (\%) & $U$ (\%) & $H$ (\%) & Seed $\sigma_H$ & AUSUC (\%) & $\mathrm{ZSL}_U$ (\%) \\
\midrule
\multicolumn{9}{l}{\rev{\textbf{(a) AID 24/6 --- Five Random Splits (across-split mean $\pm$ std)}}} \\
CLIP cosine & No & $5\times 1$ & $65.17\pm3.49$ & $66.60\pm12.92$ & $65.07\pm4.62$ & 0.00 & $57.99\pm4.55$ & $89.07\pm10.10$ \\
Calibrated CLIP ($\gamma\ge 0$ / bidir.) & Proxy & $5\times 1$ & $61.99\pm4.11$ & $76.90\pm12.00$ & $67.98\pm2.60$ & 0.00 & $57.99\pm4.55$ & $89.07\pm10.10$ \\
ESZSL (uncalib. / calibrated) & No / Proxy & $5\times 1$ & $88.40$ / $61.32$ & $13.40$ / $36.47$ & $22.65$ / $45.16\pm7.59$ & 0.00 & $32.64\pm7.03$ & $38.77\pm7.14$ \\
SAE (uncalib. / calibrated) & No / Proxy & $5\times 1$ & $96.47$ / $74.56$ & $1.17$ / $44.47$ & $2.29$ / $55.52\pm4.61$ & 0.00 & $43.33\pm5.66$ & $47.43\pm6.94$ \\
CADA-VAE-style (uncalib. / calib.) & No / Proxy & $5\times 5$ & $96.59$ / $85.26$ & $0.02$ / $14.91$ & $0.04$ / $24.83\pm3.68$ & 7.88 & $16.09\pm2.45$ & $17.55\pm2.76$ \\
f-CLSWGAN-style (uncalib. / calib.) & No / Proxy & $5\times 5$ & $96.66$ / $87.41$ & $18.28$ / $58.12$ & $30.44$ / $69.37\pm7.16$ & 2.76 & $62.34\pm11.57$ & $67.81\pm13.66$ \\
TF-VAEGAN-style (uncalib. / calib.) & No / Proxy & $5\times 5$ & $96.37$ / $86.92$ & $29.00$ / $56.84$ & $44.13$ / $68.07\pm7.20$ & 2.05 & $61.16\pm11.57$ & $66.89\pm14.25$ \\
\midrule
GenFree Linear(all) + \pcf & Proxy & $5\times 5$ & $92.64\pm1.58$ & $74.53\pm7.30$ & $82.40\pm4.05$ & 0.09 & $83.86\pm9.12$ & $89.07\pm10.10$ \\
GenFree Linear(seen) + \pcf & Proxy & $5\times 5$ & $93.03\pm1.71$ & $73.25\pm8.72$ & $81.67\pm4.95$ & 0.11 & $83.86\pm9.13$ & $89.07\pm10.10$ \\
GenFree Linear(all) + Matched($\gamma,\eta$) & Matched & $5\times 5$ & $90.55\pm4.74$ & $75.58\pm12.80$ & $81.61\pm6.37$ & 0.07 & $82.80\pm8.61$ & $89.07\pm10.10$ \\
CADA-VAE-style + \pcf & Proxy & $5\times 5$ & $93.14\pm1.81$ & $73.77\pm8.71$ & $82.05\pm5.23$ & 0.30 & $\mathbf{84.03\pm9.09}$ & $89.05\pm10.06$ \\
f-CLSWGAN-style + \pcf & Proxy & $5\times 5$ & $91.76\pm2.44$ & $76.61\pm9.27$ & $\mathbf{83.13\pm4.97}$ & 0.92 & $83.05\pm8.13$ & $87.73\pm9.41$ \\
TF-VAEGAN-style + \pcf & Proxy & $5\times 5$ & $91.26\pm1.64$ & $76.63\pm7.59$ & $83.07\pm4.12$ & 0.64 & $81.91\pm8.42$ & $87.07\pm10.31$ \\
\textbf{\ours (orig. $\mathcal{L}_{\mathrm{sp}}$)} & Proxy & $5\times 5$ & $89.15\pm4.68$ & $\mathbf{78.35\pm10.09}$ & $82.87\pm4.84$ & 0.86 & $82.46\pm8.39$ & $87.72\pm10.21$ \\
\textbf{\ours (centered $\mathcal{L}_{\mathrm{sp}}^{\mathrm{cent}}$)} & Proxy & $5\times 5$ & $90.56\pm4.24$ & $75.30\pm12.05$ & $81.55\pm6.22$ & 0.73 & $82.17\pm8.46$ & $88.05\pm10.20$ \\
\midrule
\multicolumn{9}{l}{\rev{\textbf{(b) AID 25/5 --- Five Random Splits (matching literature unseen ratio~\cite{cspwgan,rsclip})}}} \\
Calibrated CLIP & Proxy & $5\times 1$ & $61.09\pm2.92$ & $82.44\pm8.46$ & $69.88\pm1.79$ & 0.00 & $60.03\pm5.29$ & $\mathbf{92.92\pm8.70}$ \\
f-CLSWGAN-style (calibrated) & Proxy & $5\times 5$ & $87.56\pm1.54$ & $67.98\pm11.82$ & $76.00\pm7.09$ & 2.38 & $69.57\pm9.83$ & $74.45\pm10.26$ \\
TF-VAEGAN-style (calibrated) & Proxy & $5\times 5$ & $87.61\pm3.05$ & $67.66\pm12.28$ & $75.78\pm7.48$ & 1.41 & $71.15\pm8.68$ & $76.39\pm9.05$ \\
GenFree Linear(seen) + \pcf & Proxy & $5\times 5$ & $91.19\pm4.00$ & $\mathbf{83.51\pm6.66}$ & $\mathbf{86.94\pm2.33}$ & 0.08 & $\mathbf{88.09\pm7.78}$ & $\mathbf{92.92\pm8.70}$ \\
\textbf{\ours (orig. / centered)} & Proxy & $5\times 5$ & $90.35$ / $91.17$ & $82.73$ / $81.98$ & $86.19\pm3.38$ / $86.12\pm3.10$ & 0.44 / 0.38 & $86.02$ / $86.79$ & $91.52$ / $92.51$ \\
\midrule
\multicolumn{9}{l}{\rev{\textbf{(c) AID 24/6 --- Lexicographic Split (\texttt{v1\_lex\_24\_6}, 10 training seeds)}}} \\
CLIP cosine / Calibrated CLIP & No / Proxy & $1\times 1$ & $61.71$ / $55.17$ & $80.33$ / $86.33$ & $69.80$ / $67.32$ & 0.00 & $59.22$ & $88.33$ \\
ESZSL / SAE (calibrated) & Proxy & $1\times 1$ & $61.29$ / $67.17$ & $29.67$ / $43.33$ & $39.98$ / $52.68$ & 0.00 & $26.55$ / $40.83$ & $33.00$ / $43.67$ \\
f-CLSWGAN / TF-VAEGAN (calib.) & Proxy & $1\times 10$ & $90.94$ / $89.86$ & $39.52$ / $40.12$ & $54.90\pm5.17$ / $55.44\pm2.02$ & 5.17 / 2.02 & $49.25$ / $52.52$ & $55.02$ / $60.40$ \\
GenFree Linear(seen) + \pcf & Proxy & $1\times 10$ & $83.01\pm0.09$ & $82.40\pm0.12$ & $\mathbf{82.70\pm0.04}$ & 0.04 & $82.11\pm0.03$ & $88.33\pm0.00$ \\
GenFree Linear(all) + Matched & Matched & $1\times 10$ & $92.93\pm0.06$ & $65.50\pm0.24$ & $76.84\pm0.16$ & 0.16 & $\mathbf{82.57\pm0.02}$ & $88.33\pm0.00$ \\
f-CLSWGAN / TF-VAEGAN + \pcf & Proxy & $1\times 10$ & $90.71$ / $86.56$ & $71.68$ / $73.75$ & $80.06\pm1.43$ / $79.64\pm0.74$ & 1.43 / 0.74 & $80.08$ / $81.94$ & $86.60$ / $88.42$ \\
\textbf{\ours (orig. / centered)} & Proxy & $1\times 10$ & $87.64$ / $90.33$ & $72.53$ / $69.37$ & $79.35\pm1.45$ / $78.47\pm0.93$ & 1.45 / 0.93 & $78.94$ / $82.04$ & $84.88$ / $\mathbf{88.57}$ \\
\bottomrule
\end{tabular}
}
\end{table*}"""

    new_tab2 = r"""\begin{table*}[htbp]
\centering
\caption{\rev{CLIP-ViT-B/16 GZSL comparison on AID across 5 random 24/6 splits (across-split mean$\pm$std; $\sigma_{\mathrm{sd}}$ is mean within-split seed std), 5 random 25/5 splits, and the 10-seed \texttt{v1\_lex} 24/6 split. All methods share identical semantic prototypes. \texttt{Cal.} indicates seen-only proxy calibration; \texttt{Sp.$\times$Sd.} denotes splits$\times$seeds.}}
\label{tab:main_aid}
\footnotesize
\setlength{\tabcolsep}{2.2pt}
\resizebox{\linewidth}{!}{%
\begin{tabular}{>{\revcol}l>{\revcol}c>{\revcol}c>{\revcol}c>{\revcol}c>{\revcol}c>{\revcol}c>{\revcol}c>{\revcol}c}
\toprule
Method & Cal. & Sp.$\times$Sd. & $S$ (\%) & $U$ (\%) & $H$ (\%) & $\sigma_{\mathrm{sd}}$ & AUSUC (\%) & $\mathrm{ZSL}_U$ (\%) \\
\midrule
\multicolumn{9}{l}{\rev{\textbf{(a) AID 24/6 --- Five Random Splits (across-split mean $\pm$ std)}}} \\
CLIP cosine & No & $5\times 1$ & $65.17\pm3.49$ & $66.60\pm12.92$ & $65.07\pm4.62$ & 0.00 & $57.99\pm4.55$ & $89.07\pm10.10$ \\
Calibrated CLIP$^\dagger$ & Proxy & $5\times 1$ & $61.99\pm4.11$ & $76.90\pm12.00$ & $67.98\pm2.60$ & 0.00 & $57.99\pm4.55^\ddagger$ & $89.07\pm10.10^\ddagger$ \\
ESZSL (uncalib. / calib.) & No/Prx & $5\times 1$ & $88.40$ / $61.32$ & $13.40$ / $36.47$ & $22.65$ / $45.16\pm7.59$ & 0.00 & $32.64\pm7.03$ & $38.77\pm7.14$ \\
SAE (uncalib. / calib.) & No/Prx & $5\times 1$ & $96.47$ / $74.56$ & $1.17$ / $44.47$ & $2.29$ / $55.52\pm4.61$ & 0.00 & $43.33\pm5.66$ & $47.43\pm6.94$ \\
CADA-VAE-style (unc. / cal.) & No/Prx & $5\times 5$ & $96.59$ / $85.26$ & $0.02$ / $14.91$ & $0.04$ / $24.83\pm3.68$ & 7.88 & $16.09\pm2.45$ & $17.55\pm2.76$ \\
f-CLSWGAN-style (unc. / cal.) & No/Prx & $5\times 5$ & $96.66$ / $87.41$ & $18.28$ / $58.12$ & $30.44$ / $69.37\pm7.16$ & 2.76 & $62.34\pm11.57$ & $67.81\pm13.66$ \\
TF-VAEGAN-style (unc. / cal.) & No/Prx & $5\times 5$ & $96.37$ / $86.92$ & $29.00$ / $56.84$ & $44.13$ / $68.07\pm7.20$ & 2.05 & $61.16\pm11.57$ & $66.89\pm14.25$ \\
\midrule
GenFree Linear(all) + \pcf & Proxy & $5\times 5$ & $92.64\pm1.58$ & $74.53\pm7.30$ & $82.40\pm4.05$ & 0.09 & $83.86\pm9.12$ & $89.07\pm10.10^\ddagger$ \\
GenFree Linear(seen) + \pcf & Proxy & $5\times 5$ & $93.03\pm1.71$ & $73.25\pm8.72$ & $81.67\pm4.95$ & 0.11 & $83.86\pm9.13$ & $89.07\pm10.10^\ddagger$ \\
GenFree Linear(all) + Matched & Match & $5\times 5$ & $90.55\pm4.74$ & $75.58\pm12.80$ & $81.61\pm6.37$ & 0.07 & $82.80\pm8.61$ & $89.07\pm10.10^\ddagger$ \\
CADA-VAE-style + \pcf & Proxy & $5\times 5$ & $93.14\pm1.81$ & $73.77\pm8.71$ & $82.05\pm5.23$ & 0.30 & $\mathbf{84.03\pm9.09}$ & $89.05\pm10.06$ \\
f-CLSWGAN-style + \pcf & Proxy & $5\times 5$ & $91.76\pm2.44$ & $76.61\pm9.27$ & $\mathbf{83.13\pm4.97}$ & 0.92 & $83.05\pm8.13$ & $87.73\pm9.41$ \\
TF-VAEGAN-style + \pcf & Proxy & $5\times 5$ & $91.26\pm1.64$ & $76.63\pm7.59$ & $83.07\pm4.12$ & 0.64 & $81.91\pm8.42$ & $87.07\pm10.31$ \\
\textbf{\ours (orig. $\mathcal{L}_{\mathrm{sp}}$)} & Proxy & $5\times 5$ & $89.15\pm4.68$ & $\mathbf{78.35\pm10.09}$ & $82.87\pm4.84$ & 0.86 & $82.46\pm8.39$ & $87.72\pm10.21$ \\
\textbf{\ours (centered $\mathcal{L}_{\mathrm{sp}}^{\mathrm{cent}}$)} & Proxy & $5\times 5$ & $90.56\pm4.24$ & $75.30\pm12.05$ & $81.55\pm6.22$ & 0.73 & $82.17\pm8.46$ & $88.05\pm10.20$ \\
\midrule
\multicolumn{9}{l}{\rev{\textbf{(b) AID 25/5 --- Five Random Splits (matching literature unseen ratio~\cite{cspwgan,rsclip})}}} \\
CLIP cosine / Calibrated CLIP$^\dagger$ & No/Prx & $5\times 1$ & $63.92$ / $61.09$ & $72.12$ / $82.44$ & $67.62$ / $69.88\pm1.79$ & 0.00 & $60.03\pm5.29^\ddagger$ & $\mathbf{92.92\pm8.70}^\ddagger$ \\
ESZSL / SAE (calibrated) & Proxy & $5\times 1$ & $72.32$ / $83.65$ & $44.64$ / $48.04$ & $54.83$ / $59.05\pm11.83$ & 0.00 & $43.46$ / $53.46$ & $50.08$ / $58.40$ \\
CADA-VAE-style (calibrated) & Proxy & $5\times 5$ & $83.88\pm6.12$ & $15.99\pm2.71$ & $26.36\pm3.55$ & 7.78 & $17.44\pm1.56$ & $19.36\pm1.40$ \\
f-CLSWGAN / TF-VAEGAN (cal.) & Proxy & $5\times 5$ & $87.56$ / $87.61$ & $67.98$ / $67.66$ & $76.00\pm7.09$ / $75.78\pm7.48$ & 2.38 / 1.41 & $69.57$ / $71.15$ & $74.45$ / $76.39$ \\
GenFree Linear(all / seen) + \pcf & Proxy & $5\times 5$ & $91.14$ / $91.19$ & $\mathbf{83.54}$ / $83.51$ & $86.92\pm2.33$ / $\mathbf{86.94\pm2.33}$ & 0.09 / 0.08 & $\mathbf{88.10}$ / $88.09$ & $\mathbf{92.92\pm8.70}^\ddagger$ \\
f-CLSWGAN / TF-VAEGAN + \pcf & Proxy & $5\times 5$ & $91.10$ / $90.12$ & $81.62$ / $81.18$ & $85.87\pm3.35$ / $85.11\pm3.23$ & 0.38 / 0.40 & $86.49$ / $85.99$ & $91.94$ / $91.67$ \\
\textbf{\ours (orig. / centered)} & Proxy & $5\times 5$ & $90.35$ / $91.17$ & $82.73$ / $81.98$ & $86.19\pm3.38$ / $86.12\pm3.10$ & 0.44 / 0.38 & $86.02$ / $86.79$ & $91.52$ / $92.51$ \\
\midrule
\multicolumn{9}{l}{\rev{\textbf{(c) AID 24/6 --- Lexicographic Split (\texttt{v1\_lex\_24\_6}, 10 training seeds)}}} \\
CLIP cosine / Calibrated CLIP$^\dagger$ & No/Prx & $1\times 1$ & $61.71$ / $55.17$ & $80.33$ / $86.33$ & $69.80$ / $67.32$ & 0.00 & $59.22^\ddagger$ & $88.33^\ddagger$ \\
ESZSL / SAE (calibrated) & Proxy & $1\times 1$ & $61.29$ / $67.17$ & $29.67$ / $43.33$ & $39.98$ / $52.68$ & 0.00 & $26.55$ / $40.83$ & $33.00$ / $43.67$ \\
f-CLSWGAN / TF-VAEGAN (cal.) & Proxy & $1\times 10$ & $90.94$ / $89.86$ & $39.52$ / $40.12$ & $54.90\pm5.17$ / $55.44\pm2.02$ & 5.17 / 2.02 & $49.25$ / $52.52$ & $55.02$ / $60.40$ \\
GenFree Linear(seen) + \pcf & Proxy & $1\times 10$ & $83.01\pm0.09$ & $82.40\pm0.12$ & $\mathbf{82.70\pm0.04}$ & 0.04 & $82.11\pm0.03$ & $88.33\pm0.00^\ddagger$ \\
GenFree Linear(all) + Matched & Match & $1\times 10$ & $92.93\pm0.06$ & $65.50\pm0.24$ & $76.84\pm0.16$ & 0.16 & $\mathbf{82.57\pm0.02}$ & $88.33\pm0.00^\ddagger$ \\
f-CLSWGAN / TF-VAEGAN + \pcf & Proxy & $1\times 10$ & $90.71$ / $86.56$ & $71.68$ / $73.75$ & $80.06\pm1.43$ / $79.64\pm0.74$ & 1.43 / 0.74 & $80.08$ / $81.94$ & $86.60$ / $88.42$ \\
\textbf{\ours (orig. / centered)} & Proxy & $1\times 10$ & $87.64$ / $90.33$ & $72.53$ / $69.37$ & $79.35\pm1.45$ / $78.47\pm0.93$ & 1.45 / 0.93 & $78.94$ / $82.04$ & $84.88$ / $\mathbf{88.57}$ \\
\bottomrule
\multicolumn{9}{p{0.99\linewidth}}{\rev{\scriptsize $^\dagger$Non-negative ($\gamma\ge 0$) and bidirectional ($\gamma\in[-0.05,0.20]$) seen-only proxy grids selected identical $\gamma\ge 0$ values on every split. $^\ddagger$By definition, subtracting a constant seen-class margin $\gamma$ preserves the full $S$--$U$ curve (AUSUC) and unseen-only ranking ($\mathrm{ZSL}_U$) of CLIP cosine; similarly, all \texttt{GenFree} controls share frozen CLIP's $\mathrm{ZSL}_U$ because real-seen-only linear heads carry no unseen-class signal and unseen-only prediction reduces to the frozen text-prototype branch.}}
\end{tabular}
}
\end{table*}"""
    text = replace_exact(text, old_tab2, new_tab2, "6. Table 2 (AID) complete 25/5 + footnotes + legibility")

    # ------------------------------------------------------------------
    # 7. Table 3 (NWPU): Better legibility + footnotes
    # ------------------------------------------------------------------
    old_tab3 = r"""\begin{table*}[htbp]
\centering
\caption{\rev{CLIP-ViT-B/16 GZSL comparison on NWPU-RESISC45 across 5 random 35/10 splits (across-split mean$\pm$std; Seed $\sigma_H$ is mean within-split seed std) and the 10-seed \texttt{v1\_lex} 35/10 split. All methods share identical semantic prototypes.}}
\label{tab:main_nwpu}
\scriptsize
\setlength{\tabcolsep}{2.4pt}
\resizebox{\linewidth}{!}{%
\begin{tabular}{>{\revcol}l>{\revcol}c>{\revcol}c>{\revcol}c>{\revcol}c>{\revcol}c>{\revcol}c>{\revcol}c>{\revcol}c}
\toprule
Method & Calib. & Splits$\times$Seeds & $S$ (\%) & $U$ (\%) & $H$ (\%) & Seed $\sigma_H$ & AUSUC (\%) & $\mathrm{ZSL}_U$ (\%) \\
\midrule
\multicolumn{9}{l}{\rev{\textbf{(a) NWPU-RESISC45 35/10 --- Five Random Splits (across-split mean $\pm$ std)}}} \\
CLIP cosine & No & $5\times 1$ & $63.64\pm2.31$ & $64.00\pm8.16$ & $63.48\pm2.78$ & 0.00 & $56.34\pm0.83$ & $87.70\pm2.01$ \\
Calibrated CLIP ($\gamma\ge 0$ / bidir.) & Proxy & $5\times 1$ & $57.19\pm2.23$ & $77.06\pm2.86$ & $65.60\pm1.22$ & 0.00 & $56.34\pm0.83$ & $87.70\pm2.01$ \\
ESZSL (uncalib. / calibrated) & No / Proxy & $5\times 1$ & $75.09$ / $49.52$ & $13.88$ / $32.16$ & $22.86$ / $38.80\pm6.24$ & 0.00 & $25.74\pm5.89$ & $35.52\pm4.83$ \\
SAE (uncalib. / calibrated) & No / Proxy & $5\times 1$ & $92.00$ / $66.97$ & $6.40$ / $56.32$ & $11.88$ / $59.62\pm5.98$ & 0.00 & $52.33\pm8.76$ & $62.64\pm10.37$ \\
CADA-VAE-style (uncalib. / calib.) & No / Proxy & $5\times 5$ & $93.75$ / $75.50$ & $0.00$ / $8.53$ & $0.00$ / $15.02\pm2.67$ & 5.80 & $8.84\pm1.52$ & $10.68\pm1.93$ \\
f-CLSWGAN-style (uncalib. / calib.) & No / Proxy & $5\times 5$ & $93.88$ / $82.05$ & $6.78$ / $64.48$ & $12.52$ / $71.87\pm2.55$ & 1.76 & $66.50\pm2.75$ & $74.59\pm3.62$ \\
TF-VAEGAN-style (uncalib. / calib.) & No / Proxy & $5\times 5$ & $93.91$ / $87.07$ & $6.97$ / $58.65$ & $12.79$ / $69.86\pm3.12$ & 1.59 & $66.07\pm3.70$ & $74.08\pm4.74$ \\
\midrule
GenFree Linear(all) + \pcf & Proxy & $5\times 5$ & $87.77\pm3.83$ & $68.01\pm8.18$ & $76.30\pm4.46$ & 0.10 & $77.85\pm2.00$ & $87.70\pm2.01$ \\
GenFree Linear(seen) + \pcf & Proxy & $5\times 5$ & $87.77\pm3.83$ & $68.00\pm8.19$ & $76.29\pm4.46$ & 0.11 & $77.85\pm2.00$ & $87.70\pm2.01$ \\
GenFree Linear(all) + Matched($\gamma,\eta$) & Matched & $5\times 5$ & $88.00\pm5.40$ & $63.57\pm16.77$ & $72.31\pm10.89$ & 0.14 & $77.49\pm2.05$ & $87.70\pm2.01$ \\
CADA-VAE-style + \pcf & Proxy & $5\times 5$ & $87.62\pm3.56$ & $69.24\pm7.50$ & $77.08\pm4.01$ & 0.14 & $78.10\pm2.00$ & $87.67\pm1.98$ \\
f-CLSWGAN-style + \pcf & Proxy & $5\times 5$ & $87.18\pm3.59$ & $\mathbf{74.11\pm7.10}$ & $\mathbf{79.86\pm3.48}$ & 0.76 & $\mathbf{79.22\pm1.20}$ & $88.07\pm1.26$ \\
TF-VAEGAN-style + \pcf & Proxy & $5\times 5$ & $89.22\pm4.93$ & $68.04\pm11.26$ & $76.53\pm6.22$ & 0.70 & $79.07\pm2.31$ & $88.08\pm1.86$ \\
\textbf{\ours (orig. $\mathcal{L}_{\mathrm{sp}}$)} & Proxy & $5\times 5$ & $87.15\pm4.99$ & $72.57\pm10.80$ & $78.56\pm4.93$ & 0.72 & $78.95\pm2.56$ & $\mathbf{88.14\pm1.92}$ \\
\textbf{\ours (centered $\mathcal{L}_{\mathrm{sp}}^{\mathrm{cent}}$)} & Proxy & $5\times 5$ & $88.18\pm3.99$ & $70.76\pm7.65$ & $78.21\pm3.67$ & 0.55 & $78.96\pm1.26$ & $88.02\pm1.60$ \\
\midrule
\multicolumn{9}{l}{\rev{\textbf{(b) NWPU-RESISC45 35/10 --- Lexicographic Split (\texttt{v1\_lex\_35\_10}, 10 training seeds)}}} \\
CLIP cosine / Calibrated CLIP & No / Proxy & $1\times 1$ & $65.80$ / $56.31$ & $55.70$ / $73.00$ & $60.33$ / $63.58$ & 0.00 & $52.02$ & $80.10$ \\
ESZSL / SAE (calibrated) & Proxy & $1\times 1$ & $60.63$ / $68.43$ & $36.70$ / $45.10$ & $45.72$ / $54.37$ & 0.00 & $32.31$ / $42.13$ & $43.30$ / $52.50$ \\
f-CLSWGAN / TF-VAEGAN (calib.) & Proxy & $1\times 10$ & $84.58$ / $85.89$ & $61.48$ / $55.39$ & $71.15\pm2.21$ / $67.25\pm3.29$ & 2.21 / 3.29 & $67.14$ / $63.99$ & $76.13$ / $73.06$ \\
GenFree Linear(seen) + \pcf & Proxy & $1\times 10$ & $86.14\pm0.09$ & $67.47\pm0.18$ & $75.67\pm0.11$ & 0.11 & $71.50\pm0.04$ & $80.10\pm0.00$ \\
GenFree Linear(all) + Matched & Matched & $1\times 10$ & $90.10\pm0.07$ & $58.98\pm0.10$ & $71.29\pm0.06$ & 0.06 & $71.14\pm0.04$ & $80.10\pm0.00$ \\
f-CLSWGAN / TF-VAEGAN + \pcf & Proxy & $1\times 10$ & $88.87$ / $88.32$ & $68.55$ / $69.13$ & $77.39\pm0.85$ / $77.54\pm0.79$ & 0.85 / 0.79 & $75.28$ / $75.26$ & $83.16$ / $82.80$ \\
\textbf{\ours (orig. / centered)} & Proxy & $1\times 10$ & $87.83$ / $88.95$ & $\mathbf{71.00}$ / $67.65$ & $\mathbf{78.52\pm0.59}$ / $76.84\pm1.09$ & 0.59 / 1.09 & $\mathbf{75.98}$ / $75.02$ & $\mathbf{83.64}$ / $82.67$ \\
\bottomrule
\end{tabular}
}
\end{table*}"""

    new_tab3 = r"""\begin{table*}[htbp]
\centering
\caption{\rev{CLIP-ViT-B/16 GZSL comparison on NWPU-RESISC45 across 5 random 35/10 splits (across-split mean$\pm$std; $\sigma_{\mathrm{sd}}$ is mean within-split seed std) and the 10-seed \texttt{v1\_lex} 35/10 split. All methods share identical semantic prototypes. \texttt{Cal.} indicates proxy calibration; \texttt{Sp.$\times$Sd.} denotes splits$\times$seeds.}}
\label{tab:main_nwpu}
\footnotesize
\setlength{\tabcolsep}{2.2pt}
\resizebox{\linewidth}{!}{%
\begin{tabular}{>{\revcol}l>{\revcol}c>{\revcol}c>{\revcol}c>{\revcol}c>{\revcol}c>{\revcol}c>{\revcol}c>{\revcol}c}
\toprule
Method & Cal. & Sp.$\times$Sd. & $S$ (\%) & $U$ (\%) & $H$ (\%) & $\sigma_{\mathrm{sd}}$ & AUSUC (\%) & $\mathrm{ZSL}_U$ (\%) \\
\midrule
\multicolumn{9}{l}{\rev{\textbf{(a) NWPU-RESISC45 35/10 --- Five Random Splits (across-split mean $\pm$ std)}}} \\
CLIP cosine & No & $5\times 1$ & $63.64\pm2.31$ & $64.00\pm8.16$ & $63.48\pm2.78$ & 0.00 & $56.34\pm0.83$ & $87.70\pm2.01$ \\
Calibrated CLIP$^\dagger$ & Proxy & $5\times 1$ & $57.19\pm2.23$ & $77.06\pm2.86$ & $65.60\pm1.22$ & 0.00 & $56.34\pm0.83^\ddagger$ & $87.70\pm2.01^\ddagger$ \\
ESZSL (uncalib. / calib.) & No/Prx & $5\times 1$ & $75.09$ / $49.52$ & $13.88$ / $32.16$ & $22.86$ / $38.80\pm6.24$ & 0.00 & $25.74\pm5.89$ & $35.52\pm4.83$ \\
SAE (uncalib. / calib.) & No/Prx & $5\times 1$ & $92.00$ / $66.97$ & $6.40$ / $56.32$ & $11.88$ / $59.62\pm5.98$ & 0.00 & $52.33\pm8.76$ & $62.64\pm10.37$ \\
CADA-VAE-style (unc. / cal.) & No/Prx & $5\times 5$ & $93.75$ / $75.50$ & $0.00$ / $8.53$ & $0.00$ / $15.02\pm2.67$ & 5.80 & $8.84\pm1.52$ & $10.68\pm1.93$ \\
f-CLSWGAN-style (unc. / cal.) & No/Prx & $5\times 5$ & $93.88$ / $82.05$ & $6.78$ / $64.48$ & $12.52$ / $71.87\pm2.55$ & 1.76 & $66.50\pm2.75$ & $74.59\pm3.62$ \\
TF-VAEGAN-style (unc. / cal.) & No/Prx & $5\times 5$ & $93.91$ / $87.07$ & $6.97$ / $58.65$ & $12.79$ / $69.86\pm3.12$ & 1.59 & $66.07\pm3.70$ & $74.08\pm4.74$ \\
\midrule
GenFree Linear(all) + \pcf & Proxy & $5\times 5$ & $87.77\pm3.83$ & $68.01\pm8.18$ & $76.30\pm4.46$ & 0.10 & $77.85\pm2.00$ & $87.70\pm2.01^\ddagger$ \\
GenFree Linear(seen) + \pcf & Proxy & $5\times 5$ & $87.77\pm3.83$ & $68.00\pm8.19$ & $76.29\pm4.46$ & 0.11 & $77.85\pm2.00$ & $87.70\pm2.01^\ddagger$ \\
GenFree Linear(all) + Matched & Match & $5\times 5$ & $88.00\pm5.40$ & $63.57\pm16.77$ & $72.31\pm10.89$ & 0.14 & $77.49\pm2.05$ & $87.70\pm2.01^\ddagger$ \\
CADA-VAE-style + \pcf & Proxy & $5\times 5$ & $87.62\pm3.56$ & $69.24\pm7.50$ & $77.08\pm4.01$ & 0.14 & $78.10\pm2.00$ & $87.67\pm1.98$ \\
f-CLSWGAN-style + \pcf & Proxy & $5\times 5$ & $87.18\pm3.59$ & $\mathbf{74.11\pm7.10}$ & $\mathbf{79.86\pm3.48}$ & 0.76 & $\mathbf{79.22\pm1.20}$ & $88.07\pm1.26$ \\
TF-VAEGAN-style + \pcf & Proxy & $5\times 5$ & $89.22\pm4.93$ & $68.04\pm11.26$ & $76.53\pm6.22$ & 0.70 & $79.07\pm2.31$ & $88.08\pm1.86$ \\
\textbf{\ours (orig. $\mathcal{L}_{\mathrm{sp}}$)} & Proxy & $5\times 5$ & $87.15\pm4.99$ & $72.57\pm10.80$ & $78.56\pm4.93$ & 0.72 & $78.95\pm2.56$ & $\mathbf{88.14\pm1.92}$ \\
\textbf{\ours (centered $\mathcal{L}_{\mathrm{sp}}^{\mathrm{cent}}$)} & Proxy & $5\times 5$ & $88.18\pm3.99$ & $70.76\pm7.65$ & $78.21\pm3.67$ & 0.55 & $78.96\pm1.26$ & $88.02\pm1.60$ \\
\midrule
\multicolumn{9}{l}{\rev{\textbf{(b) NWPU-RESISC45 35/10 --- Lexicographic Split (\texttt{v1\_lex\_35\_10}, 10 training seeds)}}} \\
CLIP cosine / Calibrated CLIP$^\dagger$ & No/Prx & $1\times 1$ & $65.80$ / $56.31$ & $55.70$ / $73.00$ & $60.33$ / $63.58$ & 0.00 & $52.02^\ddagger$ & $80.10^\ddagger$ \\
ESZSL / SAE (calibrated) & Proxy & $1\times 1$ & $60.63$ / $68.43$ & $36.70$ / $45.10$ & $45.72$ / $54.37$ & 0.00 & $32.31$ / $42.13$ & $43.30$ / $52.50$ \\
f-CLSWGAN / TF-VAEGAN (cal.) & Proxy & $1\times 10$ & $84.58$ / $85.89$ & $61.48$ / $55.39$ & $71.15\pm2.21$ / $67.25\pm3.29$ & 2.21 / 3.29 & $67.14$ / $63.99$ & $76.13$ / $73.06$ \\
GenFree Linear(seen) + \pcf & Proxy & $1\times 10$ & $86.14\pm0.09$ & $67.47\pm0.18$ & $75.67\pm0.11$ & 0.11 & $71.50\pm0.04$ & $80.10\pm0.00^\ddagger$ \\
GenFree Linear(all) + Matched & Match & $1\times 10$ & $90.10\pm0.07$ & $58.98\pm0.10$ & $71.29\pm0.06$ & 0.06 & $71.14\pm0.04$ & $80.10\pm0.00^\ddagger$ \\
f-CLSWGAN / TF-VAEGAN + \pcf & Proxy & $1\times 10$ & $88.87$ / $88.32$ & $68.55$ / $69.13$ & $77.39\pm0.85$ / $77.54\pm0.79$ & 0.85 / 0.79 & $75.28$ / $75.26$ & $83.16$ / $82.80$ \\
\textbf{\ours (orig. / centered)} & Proxy & $1\times 10$ & $87.83$ / $88.95$ & $\mathbf{71.00}$ / $67.65$ & $\mathbf{78.52\pm0.59}$ / $76.84\pm1.09$ & 0.59 / 1.09 & $\mathbf{75.98}$ / $75.02$ & $\mathbf{83.64}$ / $82.67$ \\
\bottomrule
\multicolumn{9}{p{0.99\linewidth}}{\rev{\scriptsize $^\dagger$, $^\ddagger$Same notes as Table~\ref{tab:main_aid}: non-negative and bidirectional VLM proxy grids select identical $\gamma\ge 0$ on every split; AUSUC and $\mathrm{ZSL}_U$ of Calibrated CLIP match CLIP cosine by definition, and \texttt{GenFree} controls inherit frozen CLIP's $\mathrm{ZSL}_U$.}}
\end{tabular}
}
\end{table*}"""
    text = replace_exact(text, old_tab3, new_tab3, "7. Table 3 (NWPU) footnotes + legibility")

    # ------------------------------------------------------------------
    # 8. Sec. 4.4 Core Findings: 3 findings (drop Round-1 Finding 4),
    #    exact gain intervals, 5-split paired PCF vs f-CLSWGAN+PCF!
    # ------------------------------------------------------------------
    old_findings = r"""\begin{revblock}
\noindent\textbf{Four Core Findings from Tables~\ref{tab:main_aid}--\ref{tab:main_nwpu} and Fig.~\ref{fig:su_curves}:}
\begin{enumerate}
    \item \textbf{Fair proxy calibration lifts every single-branch baseline dramatically, yet \pcf still yields $+13$ to $+15$ pp $H$ and $+18$ to $+26$ pp AUSUC gains.} Uncalibrated SAE, ESZSL, f-CLSWGAN-style, TF-VAEGAN-style, and CADA-VAE-style collapse to $U\le 29\%$ because real seen logits dominate unseen logits. Applying identical seen-only proxy calibration raises f-CLSWGAN-style from $30.44\%$ to $69.37\%$ on AID 24/6 random splits and from $12.52\%$ to $71.87\%$ on NWPU-RESISC45 35/10 random splits (and SAE from $2.29\%$ to $55.52\%$ on AID and $11.88\%$ to $59.62\%$ on NWPU). We also resolve why Calibrated CLIP previously matched CLIP cosine on AID: raw CLIP already exhibits $U=80.33\% > S=61.71\%$ on AID \texttt{v1\_lex}, so a non-negative calibration grid selected $\gamma=0$ in Round~1; under our revised disjoint seen-only proxy, even bidirectional search $\gamma\in[-0.15,0.15]$ selects $\gamma=0.01$ on AID \texttt{v1\_lex} (and raises random-split $H$ from $65.07\%$ to $67.98\%$). Nevertheless, every calibrated single-branch baseline plateaus at $H \le 69.37\%$ (AUSUC $\le 62.34\%$) on AID 24/6 and $H \le 71.87\%$ (AUSUC $\le 66.50\%$) on NWPU 35/10, whereas \pcf pushes every compatible classifier to $H \approx 78.5$--$83.1\%$ (AUSUC $78.9$--$84.0\%$).
    \item \textbf{\pcf is the universal GZSL engine; feature synthesis provides clear, dataset-dependent added value on finer-grained NWPU-RESISC45.} Pairing a purely real-feature linear classifier with \pcf (\texttt{GenFree Linear(seen)+\pcf}) already leaps $+13.7$ pp over Calibrated CLIP on AID 24/6 random splits ($81.67\%$ vs.\ $67.98\%$) and $+10.7$ pp on NWPU 35/10 random splits ($76.29\%$ vs.\ $65.60\%$). Adding WGAN-GP feature synthesis (\ours or \texttt{f-CLSWGAN+\pcf}) further boosts NWPU-RESISC45 performance consistently across both the lexicographic split ($+2.85$ pp $H$, $+4.48$ pp AUSUC, $+3.54$ pp $\mathrm{ZSL}_U$ over \texttt{GenFree}) and the five random 35/10 splits ($78.56\%$ \ours and $79.86\%$ \texttt{f-CLSWGAN+\pcf} vs.\ $76.29\%$ \texttt{GenFree}; AUSUC $78.95$--$79.22\%$ vs.\ $77.85\%$). Conversely, on smaller 30-class AID---where frozen CLIP already achieves $88.3$--$92.9\%$ unseen-only accuracy---\texttt{GenFree+\pcf} matches or slightly exceeds GAN-based \pcf on \texttt{v1\_lex} ($82.70\%$ vs.\ $79.35\%$) and 25/5 random splits ($86.94\%$ vs.\ $86.19\%$), and trails \ours by only $0.47$--$1.20$ pp on random 24/6 splits at zero generative training cost.
    \item \textbf{Across-split variance dominates across-seed variance.} Comparing the \texttt{H (\%)} and \texttt{Seed $\sigma_H$} columns reveals a critical methodological insight: within-split training-seed standard deviation is small ($0.04$--$0.11$ pp for \texttt{GenFree+\pcf}, $0.38$--$1.45$ pp for \ours), whereas across-split standard deviation across five random class partitions is $3.1$--$4.9$ pp---nearly an order of magnitude larger. Single-split evaluations therefore capture optimization stochasticity rather than partition generalization, explaining why published multi-split standard deviations~\cite{cspwgan} are much larger than single-split seed standard deviations. Per-split breakdowns for all 17 partitions are given in Supplementary Material Section~S3.
    \item \textbf{Disjoint seen-only proxy selection outperforms our Round~1 protocol.} Holding out $20\%$ of proxy-seen images rather than evaluating proxy-seen accuracy on training samples themselves---combined with the unified $[0,5.0]\times[0,1.0]$ grid---improves \ours on the exact same \texttt{v1\_lex} splits from $76.64\%$ to $79.35\%$ on AID and from $71.09\%$ to $78.52\%$ on NWPU-RESISC45.
\end{enumerate}
\end{revblock}"""

    new_findings = r"""\begin{revblock}
\noindent\textbf{Three Core Findings from Tables~\ref{tab:main_aid}--\ref{tab:main_nwpu} and Fig.~\ref{fig:su_curves}:}
\begin{enumerate}
    \item \textbf{Fair proxy calibration lifts every single-branch baseline dramatically, yet \pcf still yields $+6.7$ to $+14.9$ pp $H$ and $+12.5$ to $+25.9$ pp AUSUC gains on CLIP-ViT-B/16.} Uncalibrated SAE, ESZSL, f-CLSWGAN-style, TF-VAEGAN-style, and CADA-VAE-style collapse to $U\le 29\%$ on the 24/6 and 35/10 splits because real seen logits dominate unseen logits. Applying identical seen-only proxy calibration raises f-CLSWGAN-style from $30.44\%$ to $69.37\%$ on AID 24/6 random splits and from $12.52\%$ to $71.87\%$ on NWPU-RESISC45 35/10 random splits (and SAE from $2.29\%$ to $55.52\%$ on AID and $11.88\%$ to $59.62\%$ on NWPU). For Calibrated CLIP, both non-negative ($\gamma\ge 0$) and bidirectional ($\gamma\in[-0.05,0.20]$) disjoint seen-only proxy searches select identical non-negative offsets on every split (raising five-split $H$ from $65.07\%$ to $67.98\%$ on AID 24/6 and from $63.48\%$ to $65.60\%$ on NWPU 35/10; on AID \texttt{v1\_lex}, where raw CLIP already has $U=80.33\% > S=61.71\%$, the proxy selects $\gamma=0.01$, yielding $67.32\%$). Nevertheless, every calibrated single-branch baseline plateaus at $H \le 69.37\%$ (AUSUC $\le 62.34\%$) on AID 24/6 and $H \le 71.87\%$ (AUSUC $\le 66.50\%$) on NWPU 35/10, whereas \ours surpasses calibrated CLIP by $+12.0$ to $+14.9$ pp $H$ ($+19.7$ to $+24.5$ pp AUSUC) and surpasses the strongest calibrated generative baseline by $+6.7$ to $+13.5$ pp $H$ ($+12.5$ to $+20.1$ pp AUSUC) on random splits (and up to $+24.5$ pp $H$ on AID \texttt{v1\_lex}).
    \item \textbf{\pcf is the universal GZSL engine; WGAN-GP feature synthesis adds dataset-dependent value on finer-grained NWPU-RESISC45, whereas structural/contrastive regularizers are split-dependent.} Pairing a purely real-feature linear classifier with \pcf (\texttt{GenFree Linear(seen)+\pcf}) already leaps $+13.7$ pp over Calibrated CLIP on AID 24/6 random splits ($81.67\%$ vs.\ $67.98\%$) and $+10.7$ pp on NWPU 35/10 random splits ($76.29\%$ vs.\ $65.60\%$). Adding WGAN-GP feature synthesis (\ours or \texttt{f-CLSWGAN+\pcf}) further boosts NWPU-RESISC45 across both the lexicographic split ($+2.85$ pp $H$, $+4.48$ pp AUSUC, $+3.54$ pp $\mathrm{ZSL}_U$ over \texttt{GenFree}) and the five random 35/10 splits ($78.56\%$ \ours and $79.86\%$ \texttt{f-CLSWGAN+\pcf} vs.\ $76.29\%$ \texttt{GenFree}; paired 5-split sign-flip test for \ours vs.\ \texttt{GenFree}: $+2.27$ pp, higher on 4/5 splits, exact $p=0.125$). Importantly, paired five-split comparisons between \ours (orig.) and plain \texttt{f-CLSWGAN+\pcf} show no systematic advantage from the structural/contrastive regularizers across random partitions: $-0.26$ pp on AID 24/6 ($p=0.750$), $+0.31$ pp on AID 25/5 ($p=0.250$), and $-1.30$ pp on NWPU 35/10 ($p=0.438$; split differences $[+0.52,-2.34,-0.19,+0.38,-4.87]$). Thus, on NWPU-RESISC45, the consistent improvement over generator-free \pcf arises primarily from semantic-conditioned WGAN-GP synthesis itself, whereas the structural/contrastive regularizers yield a statistically significant gain on \texttt{v1\_lex} (Section~\ref{sec:constraint_ablation}) but do not consistently outperform plain \texttt{f-CLSWGAN+\pcf} across random splits. Conversely, on smaller 30-class AID---where frozen CLIP already achieves $88.3$--$92.9\%$ unseen-only accuracy---\texttt{GenFree+\pcf} matches or slightly exceeds GAN-based \pcf on \texttt{v1\_lex} ($82.70\%$ vs.\ $79.35\%$) and 25/5 random splits ($86.94\%$ vs.\ $86.19\%$), and trails \ours by $1.20$ pp on random 24/6 splits ($p=0.500$) at zero generative training cost.
    \item \textbf{Across-split variance dominates across-seed variance.} Comparing the \texttt{H (\%)} and $\sigma_{\mathrm{sd}}$ columns reveals a critical methodological insight: within-split training-seed standard deviation is small ($0.04$--$0.11$ pp for \texttt{GenFree+\pcf}, $0.38$--$1.45$ pp for \ours), whereas across-split standard deviation across five random class partitions is $3.1$--$4.9$ pp---nearly an order of magnitude larger. Single-split evaluations therefore capture optimization stochasticity rather than partition generalization, explaining why published multi-split standard deviations~\cite{cspwgan} are much larger than single-split seed standard deviations. Per-split breakdowns for all 17 partitions are given in Supplementary Material Section~S3.
\end{enumerate}
\end{revblock}"""
    text = replace_exact(text, old_findings, new_findings, "8. Sec 4.4 Three Core Findings + paired 5-split tests")

    # ------------------------------------------------------------------
    # 9. Table 4 (Multi-backbone): compact header + \footnotesize
    # ------------------------------------------------------------------
    old_tab4_hdr = r"""\label{tab:backbone}
\scriptsize
\setlength{\tabcolsep}{2.6pt}
\resizebox{\linewidth}{!}{%
\begin{tabular}{>{\revcol}l>{\revcol}l>{\revcol}l>{\revcol}c>{\revcol}c>{\revcol}c>{\revcol}c>{\revcol}c>{\revcol}c}
\toprule
Dataset (Split) & Backbone & Method & Splits$\times$Seeds & $S$ (\%) & $U$ (\%) & $H$ (\%) & AUSUC (\%) & $\mathrm{ZSL}_U$ (\%) \\"""
    new_tab4_hdr = r"""\label{tab:backbone}
\footnotesize
\setlength{\tabcolsep}{2.2pt}
\resizebox{\linewidth}{!}{%
\begin{tabular}{>{\revcol}l>{\revcol}l>{\revcol}l>{\revcol}c>{\revcol}c>{\revcol}c>{\revcol}c>{\revcol}c>{\revcol}c}
\toprule
Dataset (Split) & Backbone & Method & Sp.$\times$Sd. & $S$ (\%) & $U$ (\%) & $H$ (\%) & AUSUC (\%) & $\mathrm{ZSL}_U$ (\%) \\"""
    text = replace_exact(text, old_tab4_hdr, new_tab4_hdr, "9. Table 4 header legibility")

    # ------------------------------------------------------------------
    # 10. Sec. 4.6 & Table 6: Remove "Following reviewer guidance",
    #     add RM-ANOVA df, explain m=8 Holm family, omit dz=359.7/109.4,
    #     fix exact AID PCF vs Matched CI [+1.72,+3.26] & dz=+1.89
    # ------------------------------------------------------------------
    old_sec46 = r"""Tables~\ref{tab:ablation_all} and~\ref{tab:ablation_stats} present our revised 10-seed key-module ablation on \texttt{v1\_lex} for both AID and NWPU-RESISC45, incorporating the generator-free controls alongside the four progressive evaluation variants (\texttt{Full-train}, \texttt{+Calib}, \texttt{+Fusion}, \texttt{+Calib+Fusion}). Following reviewer guidance, we omit the asymptotic $n=5$ Friedman test (whose minimum possible $p$-value of $0.0018$ merely reflects rank agreement across five seeds) and trivial effect sizes relative to the uncalibrated \texttt{Full-train} baseline. Instead, Table~\ref{tab:ablation_stats} reports Greenhouse--Geisser-corrected repeated-measures ANOVA ($F$, $\hat{\epsilon}_{\mathrm{GG}}$, $p_{\mathrm{GG}}$) over all $n=10$ seeds together with exact paired sign-flip permutation tests ($2^{10}=1{,}024$ permutations), Holm--Bonferroni multiplicity-corrected $p_{\mathrm{Holm}}$, paired Cohen's $d_z$, and 95\% nonparametric bootstrap confidence intervals (10,000 resamples) against the informative \texttt{GenFree Linear(seen)+\pcf} and \texttt{Calibrated CLIP} references."""

    new_sec46 = r"""Tables~\ref{tab:ablation_all} and~\ref{tab:ablation_stats} present our 10-seed key-module ablation on \texttt{v1\_lex} for both AID and NWPU-RESISC45, incorporating the generator-free controls alongside the four progressive evaluation variants (\texttt{Full-train}, \texttt{+Calib}, \texttt{+Fusion}, \texttt{+Calib+Fusion}). To ensure valid inference at $n=10$ training seeds and focus on informative references rather than uncalibrated collapses, Table~\ref{tab:ablation_stats} reports Greenhouse--Geisser-corrected repeated-measures ANOVA ($F$, degrees of freedom $\mathrm{df}$ and $\mathrm{df}_{\mathrm{GG}}$, $\hat{\epsilon}_{\mathrm{GG}}$, $p_{\mathrm{GG}}$) together with exact two-sided paired sign-flip permutation tests ($2^{10}=1{,}024$ permutations), Holm--Bonferroni multiplicity-corrected $p_{\mathrm{Holm}}$, paired Cohen's $d_z$, and 95\% nonparametric bootstrap confidence intervals (10,000 resamples) against the \texttt{GenFree Linear(seen)+\pcf} and \texttt{Calibrated CLIP} references."""
    text = replace_exact(text, old_sec46, new_sec46, "10a. Sec 4.6 remove reviewer guidance + RM-ANOVA df")

    old_tab6 = r"""\begin{table*}[htbp]
\centering
\caption{\rev{Ten-seed statistical inference on \texttt{v1\_lex} splits (testing training stochasticity on a fixed partition). Omnibus tests report Greenhouse--Geisser-corrected RM-ANOVA ($F$, $\hat{\epsilon}_{\mathrm{GG}}$, $p_{\mathrm{GG}}$) across the four informative fused variants (\texttt{GenFree+Matched}, \texttt{GenFree+Proxy}, \ours, \ours-centered). Paired tests report exact sign-flip permutation $p_{\mathrm{perm}}$ (exact floor $2/2^{10}=0.00195$ when all 10 seeds share the same sign), Holm-adjusted $p_{\mathrm{Holm}}$, paired Cohen's $d_z$, and 95\% nonparametric bootstrap CIs.}}
\label{tab:ablation_stats}
\scriptsize
\setlength{\tabcolsep}{2.8pt}
\resizebox{\linewidth}{!}{%
\begin{tabular}{>{\revcol}l>{\revcol}l>{\revcol}c>{\revcol}c>{\revcol}c>{\revcol}c>{\revcol}c>{\revcol}c}
\toprule
Dataset & Comparison (Metric) & $\Delta$ (pp) & 95\% Boot. CI & Cohen's $d_z$ & $p_{\mathrm{perm}}$ & $p_{\mathrm{Holm}}$ & Omnibus RM-ANOVA ($H$) \\
\midrule
\multirow{5}{*}{AID}
& GenFree(seen)+Proxy vs.\ Calib.\ CLIP ($H$) & $+15.39$ & $[+15.36, +15.41]$ & $+359.7$ & $0.00195$ & $0.0156$ & \multirow{5}{*}{\shortstack{$F=60.08$\\$\hat{\epsilon}_{\mathrm{GG}}=0.434$\\$p_{\mathrm{GG}}=2.6{\times}10^{-6}$}} \\
& \ours vs.\ Calib.\ CLIP ($H$) & $+12.03$ & $[+11.16, +12.86]$ & $+8.30$ & $0.00195$ & $0.0156$ & \\
& \ours vs.\ GenFree(seen)+Proxy ($H$) & $-3.35$ & $[-4.22, -2.53]$ & $-2.32$ & $0.00195$ & $0.0156$ & \\
& \ours (centered) vs.\ GenFree(seen)+Proxy (AUSUC) & $-0.07$ & $[-0.51, +0.42]$ & $-0.09$ & $0.78906$ & $0.7891$ & \\
& \ours vs.\ GenFree(all)+Matched ($H$) & $+2.51$ & $[+1.66, +3.32]$ & $+1.76$ & $0.00195$ & $0.0156$ & \\
\midrule
\multirow{5}{*}{NWPU}
& GenFree(seen)+Proxy vs.\ Calib.\ CLIP ($H$) & $+12.09$ & $[+12.03, +12.16]$ & $+109.4$ & $0.00195$ & $0.0156$ & \multirow{5}{*}{\shortstack{$F=42.34$\\$\hat{\epsilon}_{\mathrm{GG}}=0.470$\\$p_{\mathrm{GG}}=7.4{\times}10^{-6}$}} \\
& \ours vs.\ Calib.\ CLIP ($H$) & $+14.94$ & $[+14.62, +15.31]$ & $+25.34$ & $0.00195$ & $0.0156$ & \\
& \ours vs.\ GenFree(seen)+Proxy ($H$) & $\mathbf{+2.85}$ & $[+2.51, +3.23]$ & $+4.63$ & $0.00195$ & $0.0156$ & \\
& \ours vs.\ GenFree(seen)+Proxy (AUSUC) & $\mathbf{+4.49}$ & $[+4.18, +4.87]$ & $+7.57$ & $0.00195$ & $0.0156$ & \\
& \ours (centered) vs.\ GenFree(seen)+Proxy ($H$) & $+1.17$ & $[+0.55, +1.88]$ & $+1.03$ & $0.00586$ & $0.0156$ & \\
\bottomrule
\end{tabular}
}
\end{table*}"""

    new_tab6 = r"""\begin{table*}[htbp]
\centering
\caption{\rev{Ten-seed statistical inference on \texttt{v1\_lex} splits (testing training stochasticity on a fixed partition). Omnibus tests report Greenhouse--Geisser-corrected RM-ANOVA ($F(3,27)$, $\hat{\epsilon}_{\mathrm{GG}}$, $\mathrm{df}_{\mathrm{GG}}$, $p_{\mathrm{GG}}$) across the four informative fused variants (\texttt{GenFree+Matched}, \texttt{GenFree+Proxy}, \ours, \ours-centered). Paired tests report exact sign-flip permutation $p_{\mathrm{perm}}$ (floor $2/2^{10}=0.001953$), Holm--Bonferroni $p_{\mathrm{Holm}}$ corrected across the full $m=8$ pairwise family of Table~\ref{tab:ablation_all} variants against each reference ($8\times 0.001953=0.0156$), paired Cohen's $d_z$, and 95\% bootstrap CIs.}}
\label{tab:ablation_stats}
\scriptsize
\setlength{\tabcolsep}{2.8pt}
\resizebox{\linewidth}{!}{%
\begin{tabular}{>{\revcol}l>{\revcol}l>{\revcol}c>{\revcol}c>{\revcol}c>{\revcol}c>{\revcol}c>{\revcol}c}
\toprule
Dataset & Comparison (Metric) & $\Delta$ (pp) & 95\% Boot. CI & Cohen's $d_z$ & $p_{\mathrm{perm}}$ & $p_{\mathrm{Holm}}$ & Omnibus RM-ANOVA ($H$) \\
\midrule
\multirow{5}{*}{AID}
& GenFree(seen)+Proxy vs.\ Calib.\ CLIP ($H$) & $+15.39$ & $[+15.36, +15.41]$ & ---$^\dagger$ & $0.00195$ & $0.0156$ & \multirow{5}{*}{\shortstack{$F(3,27)=60.08$\\$\hat{\epsilon}_{\mathrm{GG}}=0.434$\\$\mathrm{df}_{\mathrm{GG}}=(1.30,11.72)$\\$p_{\mathrm{GG}}=2.6{\times}10^{-6}$}} \\
& \ours vs.\ Calib.\ CLIP ($H$) & $+12.03$ & $[+11.16, +12.86]$ & $+8.30$ & $0.00195$ & $0.0156$ & \\
& \ours vs.\ GenFree(seen)+Proxy ($H$) & $-3.35$ & $[-4.22, -2.53]$ & $-2.32$ & $0.00195$ & $0.0156$ & \\
& \ours (centered) vs.\ GenFree(seen)+Proxy (AUSUC) & $-0.07$ & $[-0.51, +0.42]$ & $-0.09$ & $0.78906$ & $0.7891$ & \\
& \ours vs.\ GenFree(all)+Matched ($H$) & $+2.51$ & $[+1.72, +3.26]$ & $+1.89$ & $0.00195$ & ---$^\ddagger$ & \\
\midrule
\multirow{5}{*}{NWPU}
& GenFree(seen)+Proxy vs.\ Calib.\ CLIP ($H$) & $+12.09$ & $[+12.03, +12.16]$ & ---$^\dagger$ & $0.00195$ & $0.0156$ & \multirow{5}{*}{\shortstack{$F(3,27)=42.34$\\$\hat{\epsilon}_{\mathrm{GG}}=0.470$\\$\mathrm{df}_{\mathrm{GG}}=(1.41,12.69)$\\$p_{\mathrm{GG}}=7.4{\times}10^{-6}$}} \\
& \ours vs.\ Calib.\ CLIP ($H$) & $+14.94$ & $[+14.62, +15.31]$ & $+25.34$ & $0.00195$ & $0.0156$ & \\
& \ours vs.\ GenFree(seen)+Proxy ($H$) & $\mathbf{+2.85}$ & $[+2.51, +3.23]$ & $+4.63$ & $0.00195$ & $0.0156$ & \\
& \ours vs.\ GenFree(seen)+Proxy (AUSUC) & $\mathbf{+4.49}$ & $[+4.18, +4.87]$ & $+7.57$ & $0.00195$ & $0.0156$ & \\
& \ours (centered) vs.\ GenFree(seen)+Proxy ($H$) & $+1.17$ & $[+0.55, +1.88]$ & $+1.03$ & $0.00586$ & $0.0156$ & \\
\bottomrule
\multicolumn{8}{p{0.98\linewidth}}{\rev{\scriptsize $^\dagger$Standardized $d_z$ is omitted when comparing near-deterministic \texttt{GenFree} ($\sigma\le 0.11$ pp) against deterministic \texttt{Calibrated CLIP} ($\sigma=0$), as near-zero difference variance inflates standardized ratios. $^\ddagger$Single planned contrast outside the $m=8$ reference-model Holm families.}}
\end{tabular}
}
\end{table*}"""
    text = replace_exact(text, old_tab6, new_tab6, "10b. Table 6 RM-ANOVA df, m=8 Holm, omit inflated dz, fix Matched CI/dz")

    # ------------------------------------------------------------------
    # 11. Sec. 4.7 & Table 7: Remove "in Round 1", explain independent
    #     10-seed run (78.31 vs 79.35), add RM-ANOVA df, drop RemoteCLIP remark
    # ------------------------------------------------------------------
    old_sec47_lead = r"To explain why structural and contrastive generator regularizers exhibited divergent effects across datasets in Round~1, we conducted a 10-seed geometric and statistical study across all eight generator objectives"
    new_sec47_lead = r"To explain why structural and contrastive generator regularizers exhibit divergent effects across datasets, we conducted a 10-seed geometric and statistical study across all eight generator objectives"
    text = replace_exact(text, old_sec47_lead, new_sec47_lead, "11a. Sec 4.7 remove Round 1")

    old_tab7_cap = r"""\caption{\rev{Ten-seed structural and contrastive constraint ablation on CLIP-ViT-B/16 (\texttt{v1\_lex} splits, fixed proxy $(\gamma,\eta)=(1.25,0.85)$ on AID and $(1.25,0.90)$ on NWPU). $\Delta H$ and exact Holm-corrected permutation $p_{\mathrm{Holm}}$ compare each variant against \texttt{WGAN-GP only}. Intra-cos is mean pairwise cosine among generated unseen features (real unseen test baseline: $0.810$ on AID, $0.830$ on NWPU); Cent.\ cos is cosine alignment between generated and real unseen class centroids.}}"""
    new_tab7_cap = r"""\caption{\rev{Ten-seed structural and contrastive constraint ablation on CLIP-ViT-B/16 (\texttt{v1\_lex} splits, fixed proxy $(\gamma,\eta)=(1.25,0.85)$ on AID and $(1.25,0.90)$ on NWPU). All eight generator objectives were trained jointly in an independent 10-seed ablation run (same seeds $\{7,\dots,47\}$; minor differences in \texttt{$+\mathcal{L}_{\mathrm{sp}}\text{(orig.)}+\mathcal{L}_{\mathrm{con}}$} relative to Table~\ref{tab:ablation_all}---$78.31\%$ vs.\ $79.35\%$ on AID, $<0.7$ seed std; $78.58\%$ vs.\ $78.52\%$ on NWPU---reflect adversarial-training stochasticity). $\Delta H$ and exact Holm-corrected $p_{\mathrm{Holm}}$ ($m=7$ family vs.\ \texttt{WGAN-GP only}) test each objective; RM-ANOVA on the four original objectives gives $F(3,27)=6.24$, $\mathrm{df}_{\mathrm{GG}}=(2.06,18.58)$ on AID and $F(3,27)=5.97$, $\mathrm{df}_{\mathrm{GG}}=(2.41,21.67)$ on NWPU. Intra-cos is mean pairwise cosine among generated unseen features (real unseen baseline: $0.810$ AID, $0.830$ NWPU); Cent.\ cos is generated-to-real unseen centroid alignment.}}"""
    text = replace_exact(text, old_tab7_cap, new_tab7_cap, "11b. Table 7 caption independent run + m=7 + df")

    old_sec47_item2 = r"confirming our modality-gap diagnosis (and delivering the highest overall RemoteCLIP AID 25/5 $H=95.06\%$ in Table~\ref{tab:backbone})."
    new_sec47_item2 = r"confirming our modality-gap diagnosis."
    text = replace_exact(text, old_sec47_item2, new_sec47_item2, "11c. Sec 4.7 item 2 drop off-topic RemoteCLIP remark")

    # ------------------------------------------------------------------
    # 12. Sec. 4.8, Fig. 4 caption, & Table 8:
    #     - 154 -> 224 grid points & (a,b)/(c,d) panel labels
    #     - remove "seen in Round 1"
    #     - unify T=0.07 decoupled row (81.82 / 77.86) + footnote for eta<=0.85
    #     - explicitly explain 0.07/T candidate gamma scaling!
    # ------------------------------------------------------------------
    old_sec48 = r"""To examine whether seen-only proxy validation accurately identifies strong target operating points and whether shared $\gamma$ across mismatched logit scales limits performance, Fig.~\ref{fig:proxy_surface} plots the seen-only proxy-$H(\gamma,\eta)$ response surfaces over the unified $[0,5.0]\times[0,1.0]$ grid together with \textbf{post-hoc} proxy-$H$ versus target-$H$ transferability scatter plots across all 154 grid points.

\begin{figure}[H]
\centering
\includegraphics[width=\linewidth]{figures_rev/fig3_proxy_surface_transfer.jpeg}
\caption{\rev{Unified calibration/fusion grid diagnostics on CLIP-ViT-B/16 (\texttt{v1\_lex} splits). (a,c) Seen-only proxy-$H(\gamma,\eta)$ surfaces over the identical $[0,5.0]\times[0,1.0]$ grid; red stars mark proxy-selected operating points ($\gamma=1.25$ is strictly interior on both datasets). (b,d) \textbf{Post-hoc} transferability scatter plots comparing proxy $H$ against target $H$ across all 154 grid points, confirming strong monotonic rank preservation (Spearman $\rho=0.859$ on AID, $\rho=0.950$ on NWPU) and low selection regret ($2.86$ and $1.23$ pp).}}
\label{fig:proxy_surface}
\end{figure}

Three quantitative conclusions emerge from Fig.~\ref{fig:proxy_surface} and Table~\ref{tab:temp_decoupled}:
\begin{enumerate}
    \item \textbf{Smooth interior proxy optima and high rank transferability.} On the unified grid, both datasets exhibit broad high-$H$ ridges with strictly interior proxy optima: $(\gamma,\eta)=(1.25,0.85)$ on AID and $(1.25,0.90)$ on NWPU-RESISC45 (eliminating the boundary saturation at $\gamma=2.0$ seen in Round~1). In post-hoc evaluation across all 154 grid coordinates, proxy $H$ correlates strongly with target $H$ on both AID (Spearman $\rho=0.859$, Pearson $r=0.934$, oracle target $H=82.21\%$ vs.\ proxy-selected $79.35\%$, selection regret $2.86$ pp) and NWPU-RESISC45 (Spearman $\rho=0.950$, Pearson $r=0.954$, oracle $79.75\%$ vs.\ proxy-selected $78.52\%$, regret $1.23$ pp).
    \item \textbf{Decoupling $(\gamma_{\mathrm{cls}},\gamma_{\mathrm{proto}})$ at $T=0.07$ helps AID but slightly hurts NWPU.} Because prototype logits $r_y(\mathbf{x})=\mathrm{sim}(\mathbf{x},\mathbf{a}_y)/T$ have smaller dynamic range at $T=0.07$ than linear classifier logits $c_y(\mathbf{x})$, we evaluate decoupled seen-only proxy selection over $(\gamma_{\mathrm{cls}},\gamma_{\mathrm{proto}},\eta)$. At $T=0.07$, decoupling selects $(0.0,1.0,0.90)$ on AID and raises target $H$ by $+2.46$ pp ($79.35\%\to 81.82\pm0.28\%$, 95\% CI $[+1.74,+3.21]$, $p_{\mathrm{perm}}=0.0020$), whereas on NWPU-RESISC45 it selects $(2.0,1.0,0.90)$ and slightly overfits the proxy split ($78.52\%\to 77.86\pm0.89\%$, $-0.66$ pp, $p_{\mathrm{perm}}=0.0039$).
    \item \textbf{Matching prototype temperature $T$ to CLIP's native logit scale improves both datasets under a single shared $\gamma$.} Table~\ref{tab:temp_decoupled} reports a post-hoc temperature sweep $T\in[0.01,0.20]$ (re-running seen-only proxy selection at every $T$). Lowering $T$ from $0.07$ toward CLIP's trained inverse logit scale ($\approx 0.01$--$0.02$) sharpens the prototype logits to match the classifier logit scale, shifting the proxy-optimal fusion weight from $\eta\approx 0.85$--$0.90$ to a balanced $\eta\approx 0.50$--$0.60$ and improving shared-$\gamma$ target $H$ on \emph{both} benchmarks: AID increases from $79.35\%$ to $82.65\pm0.59\%$ ($T=0.01$), and NWPU-RESISC45 increases from $78.52\%$ to $79.90\pm0.61\%$ ($T=0.02$; $80.28\pm0.61\%$ decoupled at $T=0.03$). Conversely, high temperatures ($T\ge 0.15$) over-flatten prototype probabilities and degrade $H$ sharply ($67.5$--$74.5\%$). Because $T=0.07$ was fixed \emph{a priori}, we keep $T=0.07$ in all main tables and report Table~\ref{tab:temp_decoupled} as an actionable post-hoc calibration finding.
\end{enumerate}

\begin{table*}[htbp]
\centering
\caption{\rev{Post-hoc prototype temperature $T$ and shared vs.\ decoupled $(\gamma_{\mathrm{cls}},\gamma_{\mathrm{proto}})$ sensitivity on CLIP-ViT-B/16 (\texttt{v1\_lex}, 10 seeds). At each $T$, $(\gamma,\eta)$ or $(\gamma_{\mathrm{cls}},\gamma_{\mathrm{proto}},\eta)$ is re-selected strictly on seen-only proxy splits.}}
\label{tab:temp_decoupled}
\scriptsize
\setlength{\tabcolsep}{3.0pt}
\resizebox{\linewidth}{!}{%
\begin{tabular}{>{\revcol}c>{\revcol}c>{\revcol}c>{\revcol}c>{\revcol}c>{\revcol}c>{\revcol}c>{\revcol}c>{\revcol}c}
\toprule
 & \multicolumn{4}{c}{\rev{\textbf{AID (\texttt{v1\_lex\_24\_6}, 10 seeds)}}} & \multicolumn{4}{c}{\rev{\textbf{NWPU-RESISC45 (\texttt{v1\_lex\_35\_10}, 10 seeds)}}} \\
\cmidrule(lr){2-5} \cmidrule(lr){6-9}
$T$ & Shared $(\gamma,\eta)$ & Shared $H$ (\%) & Decoupled $(\gamma_c,\gamma_p,\eta)$ & Decoupled $H$ (\%) & Shared $(\gamma,\eta)$ & Shared $H$ (\%) & Decoupled $(\gamma_c,\gamma_p,\eta)$ & Decoupled $H$ (\%) \\
\midrule
0.01 & $(2.00, 0.50)$ & $\mathbf{82.65\pm0.59}$ & $(1.50, 3.50, 0.50)$ & $\mathbf{82.31\pm0.50}$ & $(2.75, 0.50)$ & $79.63\pm0.59$ & $(2.50, 3.50, 0.50)$ & $79.55\pm0.63$ \\
0.02 & $(1.50, 0.70)$ & $81.43\pm0.38$ & $(1.50, 1.75, 0.60)$ & $81.41\pm0.74$ & $(2.50, 0.60)$ & $\mathbf{79.90\pm0.61}$ & $(2.00, 1.75, 0.70)$ & $79.58\pm0.51$ \\
0.03 & $(1.17, 0.80)$ & $81.38\pm0.38$ & $(1.50, 1.17, 0.80)$ & $81.18\pm0.53$ & $(1.75, 0.75)$ & $79.14\pm0.65$ & $(2.50, 1.17, 0.80)$ & $\mathbf{80.28\pm0.61}$ \\
0.05 & $(1.00, 0.85)$ & $80.97\pm0.64$ & $(1.00, 1.40, 0.80)$ & $80.44\pm0.63$ & $(1.50, 0.85)$ & $78.98\pm0.67$ & $(2.00, 1.40, 0.85)$ & $79.73\pm0.62$ \\
0.07$^\dagger$ & $(1.25, 0.85)$ & $79.35\pm1.45$ & $(0.00, 1.50, 0.85)$ & $81.78\pm0.60$ & $(1.25, 0.90)$ & $78.52\pm0.59$ & $(2.00, 1.50, 0.85)$ & $76.94\pm1.17$ \\
0.10 & $(1.00, 0.90)$ & $79.12\pm1.74$ & $(0.00, 1.75, 0.85)$ & $79.85\pm0.90$ & $(1.40, 0.90)$ & $76.59\pm1.04$ & $(2.00, 1.75, 0.85)$ & $74.56\pm1.36$ \\
0.15 & $(1.00, 0.90)$ & $71.06\pm1.02$ & $(1.50, 1.17, 0.85)$ & $65.90\pm0.89$ & $(1.50, 0.90)$ & $73.10\pm1.36$ & $(3.00, 1.17, 0.85)$ & $71.68\pm2.07$ \\
0.20 & $(1.00, 0.90)$ & $67.49\pm0.86$ & $(2.00, 0.88, 0.85)$ & $62.00\pm1.32$ & $(1.75, 0.90)$ & $74.46\pm1.46$ & $(4.00, 0.70, 0.85)$ & $73.29\pm2.01$ \\
\bottomrule
\multicolumn{9}{l}{\rev{\scriptsize $^\dagger$Default \emph{a priori} temperature used in all main benchmark tables.}}
\end{tabular}
}
\end{table*}"""

    new_sec48 = r"""To examine whether seen-only proxy validation accurately identifies strong target operating points and whether shared $\gamma$ across mismatched logit scales limits performance, Fig.~\ref{fig:proxy_surface} plots the seen-only proxy-$H(\gamma,\eta)$ response surfaces over the unified $16\times 14$ ($224$-point) grid on $[0,5.0]\times[0,1.0]$ together with \textbf{post-hoc} proxy-$H$ versus target-$H$ transferability scatter plots across all 224 grid points.

\begin{figure}[H]
\centering
\includegraphics[width=\linewidth]{figures_rev/fig3_proxy_surface_transfer.jpeg}
\caption{\rev{Unified calibration/fusion grid diagnostics on CLIP-ViT-B/16 (\texttt{v1\_lex} splits). (a,b) Seen-only proxy-$H(\gamma,\eta)$ surfaces over the identical $[0,5.0]\times[0,1.0]$ grid; red stars mark proxy-selected operating points ($\gamma=1.25$ is strictly interior on both datasets). (c,d) \textbf{Post-hoc} transferability scatter plots comparing proxy $H$ against target $H$ across all 224 grid points, confirming strong monotonic rank preservation (Spearman $\rho=0.859$ on AID, $\rho=0.950$ on NWPU) and low selection regret ($2.86$ and $1.23$ pp).}}
\label{fig:proxy_surface}
\end{figure}

Three quantitative conclusions emerge from Fig.~\ref{fig:proxy_surface} and Table~\ref{tab:temp_decoupled}:
\begin{enumerate}
    \item \textbf{Smooth interior proxy optima and high rank transferability.} On the unified grid, both datasets exhibit broad high-$H$ ridges with strictly interior proxy optima: $(\gamma,\eta)=(1.25,0.85)$ on AID and $(1.25,0.90)$ on NWPU-RESISC45 (well inside the $[0,5.0]$ calibration range with no boundary saturation). In post-hoc evaluation across all 224 grid coordinates, proxy $H$ correlates strongly with target $H$ on both AID (Spearman $\rho=0.859$, Pearson $r=0.934$, oracle target $H=82.21\%$ vs.\ proxy-selected $79.35\%$, selection regret $2.86$ pp) and NWPU-RESISC45 (Spearman $\rho=0.950$, Pearson $r=0.954$, oracle $79.75\%$ vs.\ proxy-selected $78.52\%$, regret $1.23$ pp).
    \item \textbf{Decoupling $(\gamma_{\mathrm{cls}},\gamma_{\mathrm{proto}})$ at $T=0.07$ helps AID but slightly hurts NWPU.} Because prototype logits $r_y(\mathbf{x})=\mathrm{sim}(\mathbf{x},\mathbf{a}_y)/T$ have smaller dynamic range at $T=0.07$ than linear classifier logits $c_y(\mathbf{x})$, we evaluate decoupled seen-only proxy selection over $(\gamma_{\mathrm{cls}},\gamma_{\mathrm{proto}},\eta)$ with $\eta\in[0.2,0.9]$. At $T=0.07$, decoupling selects $(0.00,1.00,0.90)$ on AID and raises target $H$ by $+2.46$ pp ($79.35\%\to 81.82\pm0.28\%$, 95\% CI $[+1.74,+3.21]$, $p_{\mathrm{perm}}=0.0020$), whereas on NWPU-RESISC45 it selects $(2.00,1.00,0.90)$ and slightly overfits the proxy split ($78.52\%\to 77.86\pm0.89\%$, $-0.66$ pp, $p_{\mathrm{perm}}=0.0039$).
    \item \textbf{Matching prototype temperature $T$ to CLIP's native logit scale improves both datasets under a single shared $\gamma$.} Table~\ref{tab:temp_decoupled} reports a post-hoc temperature sweep $T\in[0.01,0.20]$ (re-running seen-only proxy selection at every $T$). To preserve constant cosine-space margin resolution ($\Delta_{\cos}=\gamma T$) as $T$ varies, candidate prototype margins $\gamma_{\mathrm{proto}}$ (and auxiliary shared-$\gamma$ candidates augmenting Eq.~(13)) are rescaled by $0.07/T$ relative to $T=0.07$ (producing non-integer scaled entries such as $1.17$, $1.40$, $0.88$, and $0.70$). Lowering $T$ from $0.07$ toward CLIP's trained inverse logit scale ($\approx 0.01$--$0.02$) sharpens prototype logits to match the classifier logit scale, shifting the proxy-optimal fusion weight from $\eta\approx 0.85$--$0.90$ to a balanced $\eta\approx 0.50$--$0.60$ and improving shared-$\gamma$ target $H$ on \emph{both} benchmarks: AID increases from $79.35\%$ to $82.65\pm0.59\%$ ($T=0.01$), and NWPU-RESISC45 increases from $78.52\%$ to $79.90\pm0.61\%$ ($T=0.02$; $80.28\pm0.61\%$ decoupled at $T=0.03$). Conversely, high temperatures ($T\ge 0.15$) over-flatten prototype probabilities and degrade $H$ sharply ($67.5$--$74.5\%$). Because $T=0.07$ was fixed \emph{a priori}, we keep $T=0.07$ in all main tables and report Table~\ref{tab:temp_decoupled} as an actionable post-hoc calibration finding.
\end{enumerate}

\begin{table*}[htbp]
\centering
\caption{\rev{Post-hoc prototype temperature $T$ and shared vs.\ decoupled $(\gamma_{\mathrm{cls}},\gamma_{\mathrm{proto}})$ sensitivity on CLIP-ViT-B/16 (\texttt{v1\_lex}, 10 seeds). At each $T$, $(\gamma,\eta)$ or $(\gamma_{\mathrm{cls}},\gamma_{\mathrm{proto}},\eta)$ is re-selected strictly on seen-only proxy splits. Candidate prototype margins (and auxiliary shared-$\gamma$ points augmenting Eq.~(13)) are scaled by $0.07/T$ to maintain constant cosine-space margin resolution across $T$ (accounting for values such as $1.17, 1.40, 0.88, 0.70$).}}
\label{tab:temp_decoupled}
\scriptsize
\setlength{\tabcolsep}{3.0pt}
\resizebox{\linewidth}{!}{%
\begin{tabular}{>{\revcol}c>{\revcol}c>{\revcol}c>{\revcol}c>{\revcol}c>{\revcol}c>{\revcol}c>{\revcol}c>{\revcol}c}
\toprule
 & \multicolumn{4}{c}{\rev{\textbf{AID (\texttt{v1\_lex\_24\_6}, 10 seeds)}}} & \multicolumn{4}{c}{\rev{\textbf{NWPU-RESISC45 (\texttt{v1\_lex\_35\_10}, 10 seeds)}}} \\
\cmidrule(lr){2-5} \cmidrule(lr){6-9}
$T$ & Shared $(\gamma,\eta)$ & Shared $H$ (\%) & Decoupled $(\gamma_c,\gamma_p,\eta)$ & Decoupled $H$ (\%) & Shared $(\gamma,\eta)$ & Shared $H$ (\%) & Decoupled $(\gamma_c,\gamma_p,\eta)$ & Decoupled $H$ (\%) \\
\midrule
0.01 & $(2.00, 0.50)$ & $\mathbf{82.65\pm0.59}$ & $(1.50, 3.50, 0.50)$ & $\mathbf{82.31\pm0.50}$ & $(2.75, 0.50)$ & $79.63\pm0.59$ & $(2.50, 3.50, 0.50)$ & $79.55\pm0.63$ \\
0.02 & $(1.50, 0.70)$ & $81.43\pm0.38$ & $(1.50, 1.75, 0.60)$ & $81.41\pm0.74$ & $(2.50, 0.60)$ & $\mathbf{79.90\pm0.61}$ & $(2.00, 1.75, 0.70)$ & $79.58\pm0.51$ \\
0.03 & $(1.17, 0.80)$ & $81.38\pm0.38$ & $(1.50, 1.17, 0.80)$ & $81.18\pm0.53$ & $(1.75, 0.75)$ & $79.14\pm0.65$ & $(2.50, 1.17, 0.80)$ & $\mathbf{80.28\pm0.61}$ \\
0.05 & $(1.00, 0.85)$ & $80.97\pm0.64$ & $(1.00, 1.40, 0.80)$ & $80.44\pm0.63$ & $(1.50, 0.85)$ & $78.98\pm0.67$ & $(2.00, 1.40, 0.85)$ & $79.73\pm0.62$ \\
0.07$^\dagger$ & $(1.25, 0.85)$ & $79.35\pm1.45$ & $(0.00, 1.00, 0.90)^\ddagger$ & $81.82\pm0.28^\ddagger$ & $(1.25, 0.90)$ & $78.52\pm0.59$ & $(2.00, 1.00, 0.90)^\ddagger$ & $77.86\pm0.89^\ddagger$ \\
0.10 & $(1.00, 0.90)$ & $79.12\pm1.74$ & $(0.00, 1.75, 0.85)$ & $79.85\pm0.90$ & $(1.40, 0.90)$ & $76.59\pm1.04$ & $(2.00, 1.75, 0.85)$ & $74.56\pm1.36$ \\
0.15 & $(1.00, 0.90)$ & $71.06\pm1.02$ & $(1.50, 1.17, 0.85)$ & $65.90\pm0.89$ & $(1.50, 0.90)$ & $73.10\pm1.36$ & $(3.00, 1.17, 0.85)$ & $71.68\pm2.07$ \\
0.20 & $(1.00, 0.90)$ & $67.49\pm0.86$ & $(2.00, 0.88, 0.85)$ & $62.00\pm1.32$ & $(1.75, 0.90)$ & $74.46\pm1.46$ & $(4.00, 0.70, 0.85)$ & $73.29\pm2.01$ \\
\bottomrule
\multicolumn{9}{p{0.98\linewidth}}{\rev{\scriptsize $^\dagger$Default \emph{a priori} temperature used in all main benchmark tables. $^\ddagger$At $T=0.07$, decoupled search spans the full $\eta\in[0.2,0.9]$ grid (consistent with item~2 in text); restricting the decoupled search to $\eta\le 0.85$ (as in the auxiliary multi-$T$ sweep) selects $(0.00,1.50,0.85)\to 81.78\pm0.60\%$ on AID and $(2.00,1.50,0.85)\to 76.94\pm1.17\%$ on NWPU.}}
\end{tabular}
}
\end{table*}"""
    text = replace_exact(text, old_sec48, new_sec48, "12. Sec 4.8 + Fig 4 (224 pts, a,b/c,d) + Table 8 unified T=0.07 & 0.07/T scaling")

    # ------------------------------------------------------------------
    # 13. Sec. 4.9 & Tables 9-10: Explain 5-seed subset {7,11,19,23,29},
    #     remove "under Round 1 settings", fix all 3 Table 10 claims
    # ------------------------------------------------------------------
    old_tab9_cap = r"""\caption{\rev{Post-hoc sensitivity diagnostics for pseudo-feature counts $(N_{\mathrm{syn}}^s,N_{\mathrm{syn}}^u)$, structural weight $\lambda_{\mathrm{sp}}$, and contrastive temperature $\tau_{\mathrm{con}}$ on CLIP-ViT-B/16 (\texttt{v1\_lex}, 5 seeds, fixed proxy $(\gamma,\eta)$). \emph{A priori} defaults used in all main tables are marked with $^\dagger$.}}"""
    new_tab9_cap = r"""\caption{\rev{Post-hoc sensitivity diagnostics for pseudo-feature counts $(N_{\mathrm{syn}}^s,N_{\mathrm{syn}}^u)$, structural weight $\lambda_{\mathrm{sp}}$, and contrastive temperature $\tau_{\mathrm{con}}$ on CLIP-ViT-B/16 (\texttt{v1\_lex}, 5-seed subset $\{7,11,19,23,29\}$, fixed proxy $(\gamma,\eta)$). Each sweep block runs an independent 5-seed retraining batch, accounting for expected adversarial-training variance among default rows marked with $^\dagger$ ($78.74$--$79.47\%$ vs.\ 10-seed $79.35\%$ in Table~\ref{tab:ablation_all}).}}"""
    text = replace_exact(text, old_tab9_cap, new_tab9_cap, "13a. Table 9 caption 5-seed subset & independent runs")

    old_sec49_r1 = r"Similarly, our post-hoc duration check at 100/200/300 generator epochs showed non-monotonic variation on AID ($76.56\%/75.33\%/76.48\%$ under Round~1 settings) and gradual unseen-accuracy gains on NWPU ($70.71\%/73.35\%/74.08\%$), supporting 100 epochs as a balanced unified cross-dataset schedule."
    new_sec49_r1 = r"Similarly, an auxiliary duration check at 100/200/300 generator epochs under a fixed calibration operating point showed non-monotonic variation on AID ($76.56\%/75.33\%/76.48\%$) and gradual unseen-accuracy gains on NWPU ($70.71\%/73.35\%/74.08\%$), supporting 100 epochs as a balanced unified cross-dataset schedule."
    text = replace_exact(text, old_sec49_r1, new_sec49_r1, "13b. Sec 4.9 remove Round 1")

    old_tab10_cap = r"""\caption{\rev{Prompt and class-description sensitivity across four semantic prototype sets on \texttt{v1\_lex} splits (5 seeds per stochastic model; proxy $(\gamma,\eta)$ re-selected per prompt set). All models in each row share the exact same semantic prototypes.}}"""
    new_tab10_cap = r"""\caption{\rev{Prompt and class-description sensitivity across four semantic prototype sets on \texttt{v1\_lex} splits (independent 5-seed runs using seeds $\{7,11,19,23,29\}$; proxy $(\gamma,\eta)$ re-selected per prompt set, explaining minor seed-subset differences from the 10-seed \texttt{llm\_v1} run in Table~\ref{tab:ablation_all}). All models in each row share the exact same semantic prototypes.}}"""
    text = replace_exact(text, old_tab10_cap, new_tab10_cap, "13c. Table 10 caption 5-seed subset")

    old_sec49_prompts = r"""Table~\ref{tab:prompts} confirms strong robustness across prompt wording and uncovers an informative encoder--prompt interaction:
(i) Even with a single plain template containing zero LLM-authored text (\texttt{plain\_template}), \pcf raises $H$ by $+9.2$ to $+16.3$ pp over Calibrated VLM across CLIP-ViT-B/16 and NWPU RemoteCLIP (e.g., AID CLIP $62.88\%\to 76.79$--$79.16\%$; NWPU RemoteCLIP $67.02\%\to 79.32\%$).
(ii) On NWPU-RESISC45, \ours (orig.\ or centered) surpasses \texttt{GenFree+\pcf} on \emph{all eight} prompt--backbone combinations (by $+0.46$ to $+5.98$ pp), peaking with the independent \texttt{llm\_v2} set at $79.48\pm0.41\%$ (CLIP-ViT-B/16) and $80.57\pm0.18\%$ (RemoteCLIP-ViT-B/32).
(iii) General-domain CLIP-ViT-B/16 benefits monotonically from richer visual descriptions (\texttt{llm\_v1}/\texttt{llm\_v2} outperform templates by $+3$--$5$ pp), whereas RemoteCLIP-ViT-B/32 on AID peaks on concise remote-sensing templates (\texttt{generic\_ensemble}: $94.47\pm0.37\%$, AUSUC $95.62\%$, $+2.15$ pp over \texttt{GenFree+\pcf}), reflecting RemoteCLIP's caption-style pretraining distribution."""

    new_sec49_prompts = r"""Table~\ref{tab:prompts} confirms strong robustness across prompt wording and uncovers an informative encoder--prompt interaction:
(i) Even with a single plain template containing zero LLM-authored text (\texttt{plain\_template}), \pcf raises $H$ over Calibrated VLM by $+7.36$ to $+16.28$ pp across CLIP-ViT-B/16 and NWPU RemoteCLIP (e.g., AID CLIP $62.88\%\to 75.98$--$79.16\%$; NWPU CLIP $64.35\%\to 71.71$--$74.04\%$; NWPU RemoteCLIP $67.02\%\to 77.01$--$79.32\%$), and still adds $+0.76$ to $+2.58$ pp on AID RemoteCLIP where calibrated zero-shot RemoteCLIP already starts at $89.58\%$ (rising to $+2.93$ pp on \texttt{generic\_ensemble}).
(ii) On NWPU-RESISC45, \ours (centered) alone outperforms \texttt{GenFree+\pcf} on all eight prompt--backbone combinations (by $+0.27$ to $+5.44$ pp), \ours (orig.) outperforms it on seven of eight (all except CLIP \texttt{plain\_template}), and the stronger of the two variants leads by $+0.46$ to $+5.98$ pp, peaking with the independent \texttt{llm\_v2} set at $79.48\pm0.41\%$ (CLIP-ViT-B/16) and $80.57\pm0.18\%$ (RemoteCLIP-ViT-B/32).
(iii) Under general-domain CLIP-ViT-B/16, fused \pcf methods consistently gain from richer visual descriptions (\texttt{llm\_v1}/\texttt{llm\_v2} outperform templates by $+3$--$5$ pp, whereas standalone Calibrated CLIP on NWPU dips slightly on \texttt{llm\_v1} at $63.58\%$ before rising to $71.07\%$ on \texttt{llm\_v2}); conversely, RemoteCLIP-ViT-B/32 on AID peaks on concise remote-sensing templates (\texttt{generic\_ensemble}: $94.47\pm0.37\%$, AUSUC $95.62\%$, $+2.15$ pp over \texttt{GenFree+\pcf}), reflecting RemoteCLIP's caption-style pretraining distribution."""
    text = replace_exact(text, old_sec49_prompts, new_sec49_prompts, "13d. Sec 4.9 fix all 3 Table 10 claims")

    # ------------------------------------------------------------------
    # 14. Sec. 4.10: Remove "Replacing the single-seed diagnostic of our earlier submission"
    # ------------------------------------------------------------------
    old_sec410 = r"Replacing the single-seed diagnostic of our earlier submission, Table~\ref{tab:classwise} reports 10-seed averaged per-class accuracies"
    new_sec410 = r"To quantify per-class error structure reliably across training seeds, Table~\ref{tab:classwise} reports 10-seed averaged per-class accuracies"
    text = replace_exact(text, old_sec410, new_sec410, "14. Sec 4.10 remove earlier submission")

    # ------------------------------------------------------------------
    # 15. Sec. 4.11 & Table 12: Rename Frozen CLIP row + explicit 3 caveats
    # ------------------------------------------------------------------
    old_sec411 = r"""\subsection{External Literature Context (Conventional ZSL Unseen-Only Accuracy)}\label{sec:literature}
\begin{revblock}
Table~\ref{tab:literature} contextualizes our framework against published remote sensing ZSL and VLM benchmarks~\cite{cspwgan,rsclip} using the \emph{exact matching task metric}---conventional unseen-only top-1 accuracy ($\mathrm{ZSL}_U$) across five random 25/5 splits on AID and five random 35/10 splits on NWPU-RESISC45. We explicitly separate classical ResNet/attribute-based ZSL baselines (2015--2022) from modern vision--language models, which constitute the relevant yardstick. Without any unseen-class fine-tuning or pseudo-labeling, our frozen CLIP-ViT-B/16 pipeline achieves $\mathrm{ZSL}_U = 91.52\pm8.07\%$ (orig.) / $92.51\pm8.11\%$ (centered) on AID 25/5 and $88.14\pm1.92\%$ on NWPU 35/10, comparing favorably with RS-CLIP ($87.52\%$ and $85.76\%$) while simultaneously delivering strong generalized seen+unseen accuracy ($H = 86.19\%$ and $78.56\%$). With RemoteCLIP-ViT-B/32, $\mathrm{ZSL}_U$ rises to $98.47\pm0.99\%$ on AID 25/5 (centered \ours, $H=95.06\%$) and $87.25\pm3.51\%$ on NWPU 35/10 ($H=79.65$--$80.71\%$).
\end{revblock}

\begin{table}[H]
\centering
\caption{\rev{External literature context using matching conventional unseen-only zero-shot accuracy ($\mathrm{ZSL}_U$, \%) on AID 25/5 and NWPU-RESISC45 35/10 splits. Classical attribute/ResNet methods (SSE--CSPWGAN~\cite{cspwgan}) are separated from VLM baselines (RS-CLIP~\cite{rsclip} and our 5-split results).}}
\label{tab:literature}
\scriptsize
\setlength{\tabcolsep}{3.5pt}
\begin{tabular}{>{\revcol}l>{\revcol}l>{\revcol}c>{\revcol}c}
\toprule
Category & Method & AID 25/5 ($\mathrm{ZSL}_U$) & NWPU 35/10 ($\mathrm{ZSL}_U$) \\
\midrule
\multirow{7}{*}{\shortstack[l]{ResNet / Attr.\\(from~\cite{cspwgan})}}
& SSE & $46.11\pm7.21$ & $33.36\pm3.58$ \\
& DMaP & $43.40\pm7.29$ & $49.53\pm6.31$ \\
& SAE & $47.34\pm8.42$ & $44.81\pm4.73$ \\
& ZSC-SA & $50.87\pm8.74$ & $48.40\pm6.36$ \\
& VSC & $52.61\pm8.37$ & $50.68\pm6.60$ \\
& f-CLSWGAN & $50.68\pm11.25$ & $45.35\pm6.37$ \\
& CSPWGAN & $55.86\pm10.60$ & $50.66\pm5.86$ \\
\midrule
\multirow{5}{*}{\shortstack[l]{Vision--Language\\(relevant yardstick)}}
& RS-CLIP~\cite{rsclip} & $87.52$ & $85.76$ \\
& CLIP / GenFree+\pcf (ours, 5 splits) & $92.92\pm8.70$ & $87.70\pm2.01$ \\
& \ours orig.\ (CLIP-ViT-B/16, 5 splits) & $91.52\pm8.07$ & $88.14\pm1.92$ \\
& \ours centered (CLIP-ViT-B/16, 5 splits) & $92.51\pm8.11$ & $88.02\pm1.60$ \\
& \ours centered (RemoteCLIP-B/32, 5 splits) & $\mathbf{98.47\pm0.99}$ & $87.25\pm3.51$ \\
\bottomrule
\end{tabular}
\end{table}"""

    new_sec411 = r"""\subsection{External Literature Context (Conventional ZSL Unseen-Only Accuracy)}\label{sec:literature}
\begin{revblock}
Table~\ref{tab:literature} contextualizes our framework against published remote sensing ZSL and VLM benchmarks~\cite{cspwgan,rsclip} using the \emph{exact matching task metric}---conventional unseen-only top-1 accuracy ($\mathrm{ZSL}_U$) across five random 25/5 splits on AID and five random 35/10 splits on NWPU-RESISC45. We explicitly separate classical ResNet/attribute-based ZSL baselines (2015--2022) from modern vision--language models, which constitute the relevant yardstick. Three caveats govern interpretation of Table~\ref{tab:literature}: (i) on AID 25/5, \ours ($\mathrm{ZSL}_U = 91.52\pm8.07\%$ orig., $92.51\pm8.11\%$ centered) sits slightly below frozen CLIP-ViT-B/16 cosine ($92.92\pm8.70\%$), meaning the high conventional $\mathrm{ZSL}_U$ relative to RS-CLIP ($87.52\%$) originates from the frozen CLIP/RemoteCLIP visual--semantic backbone and class descriptions rather than from our GZSL fusion or synthesis modules (whose role is elevating joint seen+unseen $H$ to $86.19\%$ on CLIP and $95.06\%$ on RemoteCLIP); (ii) our five random 25/5 and 35/10 splits differ from the specific class partitions used in RS-CLIP~\cite{rsclip}; and (iii) across-split standard deviation on AID 25/5 is substantial ($\pm 8.1$--$8.7$ pp). Accordingly, Table~\ref{tab:literature} serves as contextual reference confirming that our GZSL framework preserves strong conventional unseen-only accuracy while dramatically improving generalized seen+unseen recognition.
\end{revblock}

\begin{table}[H]
\centering
\caption{\rev{External literature context using matching conventional unseen-only zero-shot accuracy ($\mathrm{ZSL}_U$, \%) on AID 25/5 and NWPU-RESISC45 35/10 splits. Classical attribute/ResNet methods (SSE--CSPWGAN~\cite{cspwgan}) are separated from VLM baselines (RS-CLIP~\cite{rsclip} and our 5-split evaluations on different random partitions).}}
\label{tab:literature}
\scriptsize
\setlength{\tabcolsep}{3.5pt}
\begin{tabular}{>{\revcol}l>{\revcol}l>{\revcol}c>{\revcol}c}
\toprule
Category & Method & AID 25/5 ($\mathrm{ZSL}_U$) & NWPU 35/10 ($\mathrm{ZSL}_U$) \\
\midrule
\multirow{7}{*}{\shortstack[l]{ResNet / Attr.\\(from~\cite{cspwgan})}}
& SSE & $46.11\pm7.21$ & $33.36\pm3.58$ \\
& DMaP & $43.40\pm7.29$ & $49.53\pm6.31$ \\
& SAE & $47.34\pm8.42$ & $44.81\pm4.73$ \\
& ZSC-SA & $50.87\pm8.74$ & $48.40\pm6.36$ \\
& VSC & $52.61\pm8.37$ & $50.68\pm6.60$ \\
& f-CLSWGAN & $50.68\pm11.25$ & $45.35\pm6.37$ \\
& CSPWGAN & $55.86\pm10.60$ & $50.66\pm5.86$ \\
\midrule
\multirow{5}{*}{\shortstack[l]{Vision--Language\\(relevant yardstick)}}
& RS-CLIP~\cite{rsclip} & $87.52$ & $85.76$ \\
& Frozen CLIP-ViT-B/16 cosine$^\dagger$ (5 splits) & $92.92\pm8.70$ & $87.70\pm2.01$ \\
& \ours orig.\ (CLIP-ViT-B/16, 5 splits) & $91.52\pm8.07$ & $88.14\pm1.92$ \\
& \ours centered (CLIP-ViT-B/16, 5 splits) & $92.51\pm8.11$ & $88.02\pm1.60$ \\
& \ours centered (RemoteCLIP-B/32, 5 splits) & $\mathbf{98.47\pm0.99}$ & $87.25\pm3.51$ \\
\bottomrule
\multicolumn{4}{p{0.94\linewidth}}{\rev{\scriptsize $^\dagger$Identical $\mathrm{ZSL}_U$ is achieved by \texttt{GenFree+\pcf}, since unseen-only prediction reduces to the frozen text-prototype branch.}}
\end{tabular}
\end{table}"""
    text = replace_exact(text, old_sec411, new_sec411, "15. Sec 4.11 & Table 12 rename Frozen CLIP + 3 explicit caveats")

    # ------------------------------------------------------------------
    # 16. Sec. 4.12 Discussion & Sec. 5 Conclusion: Exact intervals +
    #     separate WGAN-GP synthesis from dataset/split-dependent SPC regularizers
    # ------------------------------------------------------------------
    old_disc = r"""\noindent\textbf{When Does Feature Synthesis Matter Beyond Proxy-Calibrated Prototype Fusion?}
Our revised controlled experiments yield a clean, actionable conclusion for remote sensing GZSL practitioners. Across both benchmarks, both backbones, and all 17 splits, \textbf{Proxy-Calibrated Prototype Fusion (\pcf)} is the primary engine of GZSL performance: fusing a calibrated seen-class visual classifier with calibrated VLM text prototypes lifts $H$ by $+12$ to $+15$ percentage points and AUSUC by $+18$ to $+26$ points over every calibrated single-branch baseline. On top of \pcf, semantic-conditioned WGAN-GP feature synthesis provides statistically significant gains when class granularity is high and zero-shot VLM accuracy leaves headroom---specifically on 45-class NWPU-RESISC45 ($+2.85$ pp $H$ and $+4.49$ pp AUSUC on \texttt{v1\_lex}, $+2.27$ pp $H$ across 5 random splits), where synthetic unseen features sharpen fine-grained decision boundaries in the classifier branch. Conversely, on smaller 30-class AID---where raw VLM unseen accuracy already exceeds $88$--$93\%$---a generator-free linear classifier paired with \pcf (\texttt{GenFree+\pcf}) matches or nearly matches GAN-based \pcf at a fraction of the compute cost. Reporting both regimes transparently provides practitioners with a principled guideline: deploy \texttt{GenFree+\pcf} as a fast, strong baseline, and add semantic-conditioned feature synthesis when scaling to larger, finer-grained category taxonomies."""

    new_disc = r"""\noindent\textbf{When Does Feature Synthesis Matter Beyond Proxy-Calibrated Prototype Fusion?}
Our controlled experiments yield a clean, actionable conclusion for remote sensing GZSL practitioners. Across both benchmarks, both backbones, and all 17 splits, \textbf{Proxy-Calibrated Prototype Fusion (\pcf)} is the primary engine of GZSL performance: fusing a calibrated visual classifier with calibrated VLM text prototypes lifts $H$ by $+7.4$ to $+16.4$ percentage points and AUSUC by $+11.8$ to $+25.9$ points over calibrated VLMs across both backbones, and by $+6.7$ to $+13.5$ points in $H$ ($+12.5$ to $+20.1$ points in AUSUC) over the strongest calibrated single-branch generative baseline on random CLIP splits (and up to $+24.5$ points on AID \texttt{v1\_lex}). On top of \pcf, semantic-conditioned WGAN-GP feature synthesis provides clear additional value when class granularity is high and zero-shot VLM accuracy leaves headroom---specifically on 45-class NWPU-RESISC45 ($+2.85$ pp $H$ and $+4.49$ pp AUSUC on \texttt{v1\_lex}, $p_{\mathrm{perm}}=0.0020$, $p_{\mathrm{Holm}}=0.0156$; $+2.27$ to $+2.56$ pp $H$ across 5 random splits), where synthetic unseen features sharpen fine-grained classifier decision boundaries. At the same time, our controlled ablations show that the structural and contrastive generator regularizers ($\mathcal{L}_{\mathrm{sp}}$, $\mathcal{L}_{\mathrm{con}}$) are dataset- and split-dependent rather than universally beneficial: they yield a significant gain on NWPU \texttt{v1\_lex} ($+1.11$ pp, $p_{\mathrm{Holm}}=0.0137$) but reduce AID \texttt{v1\_lex} ($-1.69$ pp, $p_{\mathrm{Holm}}=0.0352$) and do not systematically outperform plain \texttt{f-CLSWGAN+\pcf} across random splits. Conversely, on smaller 30-class AID---where raw VLM unseen accuracy already reaches $88$--$98\%$---a generator-free linear classifier paired with \pcf (\texttt{GenFree+\pcf}) matches or nearly matches GAN-based \pcf at a fraction of the compute cost. Reporting all three effects transparently offers a principled guideline: deploy \texttt{GenFree+\pcf} as a fast, strong baseline, add WGAN-GP feature synthesis for larger, finer-grained taxonomies, and treat structural/contrastive generator regularizers as optional domain-specific components to be verified via seen-only proxy validation."""
    text = replace_exact(text, old_disc, new_disc, "16a. Sec 4.12 Discussion exact intervals & 3-way decomposition")

    old_conc = r"""\rev{Extensive multi-split, multi-backbone, and generator-free control experiments establish that (i) fair seen-only proxy calibration dramatically improves conventional generative baselines yet still leaves a $+13$ to $+15$ percentage-point gap relative to \pcf; (ii) \pcf is the dominant, model-agnostic mechanism behind high GZSL harmonic mean and threshold-free AUSUC; (iii) semantic-conditioned feature synthesis adds statistically significant gains over generator-free \pcf on finer-grained 45-class NWPU-RESISC45 while offering comparable accuracy on 30-class AID; and (iv) matching the prototype temperature $T$ to CLIP's native sharp logit scale further elevates dual-branch fusion on both benchmarks.}"""

    new_conc = r"""\rev{Extensive multi-split, multi-backbone, and generator-free control experiments establish that (i) fair seen-only proxy calibration dramatically improves conventional generative baselines yet still leaves a $+6.7$ to $+16.4$ percentage-point gap relative to \pcf across single-branch VLM and generative baselines; (ii) \pcf is the dominant, model-agnostic mechanism behind high GZSL harmonic mean and threshold-free AUSUC; (iii) semantic-conditioned WGAN-GP feature synthesis adds statistically significant gains over generator-free \pcf on finer-grained 45-class NWPU-RESISC45 while offering comparable accuracy on 30-class AID, whereas structural and contrastive generator regularizers exhibit dataset- and split-dependent behavior and do not systematically outperform plain \texttt{f-CLSWGAN+\pcf} across random splits; and (iv) matching the prototype temperature $T$ to CLIP's native sharp logit scale further elevates dual-branch fusion on both benchmarks.}"""
    text = replace_exact(text, old_conc, new_conc, "16b. Sec 5 Conclusion exact intervals & SPC regularizer scoping")

    # ------------------------------------------------------------------
    # 17. Bibliography: Fix [25] pp. 1--14 + add WiSE-FT & Tip-Adapter
    # ------------------------------------------------------------------
    old_bib25 = r"\rev{Y. Liu, W. Luo, X. Gao, J. Han, and L. Shao, ``Robust and discriminative visual-semantic alignment for zero-shot remote sensing image scene classification,'' \emph{IEEE Trans. Geosci. Remote Sens.}, vol. 63, pp. 1--15, 2025, doi: 10.1109/TGRS.2025.3591186.}"
    new_bib25 = r"\rev{Y. Liu, W. Luo, X. Gao, J. Han, and L. Shao, ``Robust and discriminative visual-semantic alignment for zero-shot remote sensing image scene classification,'' \emph{IEEE Trans. Geosci. Remote Sens.}, vol. 63, pp. 1--14, 2025, doi: 10.1109/TGRS.2025.3591186.}"
    text = replace_exact(text, old_bib25, new_bib25, "17a. Fix ref [25] pp. 1--14")

    old_bib_end = r"""\bibitem{he2026sarzsd}
\rev{D. He, Y. He, and G. Gao, ``Scattering-attention semi-supervised-guided reinforced region proposal network for zero-shot detection on SAR images,'' \emph{IEEE Trans. Geosci. Remote Sens.}, vol. 64, pp. 1--16, 2026, doi: 10.1109/TGRS.2025.3631095.}
\end{thebibliography}"""
    new_bib_end = r"""\bibitem{he2026sarzsd}
\rev{D. He, Y. He, and G. Gao, ``Scattering-attention semi-supervised-guided reinforced region proposal network for zero-shot detection on SAR images,'' \emph{IEEE Trans. Geosci. Remote Sens.}, vol. 64, pp. 1--16, 2026, doi: 10.1109/TGRS.2025.3631095.}

\bibitem{wiseft}
\rev{M. Wortsman \emph{et al.}, ``Robust fine-tuning of zero-shot models,'' in \emph{Proc. CVPR}, 2022, pp. 7959--7971.}

\bibitem{tipadapter}
\rev{R. Zhang, W. Zhang, R. Fang, P. Gao, K. Li, J. Dai, Y. Qiao, and H. Li, ``Tip-Adapter: Training-free adaption of CLIP for few-shot classification,'' in \emph{Proc. ECCV}, 2022, pp. 493--510.}
\end{thebibliography}"""
    text = replace_exact(text, old_bib_end, new_bib_end, "17b. Add WiSE-FT & Tip-Adapter citations")

    # ------------------------------------------------------------------
    # Verification checks: Zero residual revision meta-language or stale 154
    # ------------------------------------------------------------------
    forbidden = [
        "Round 1",
        "Round~1",
        "initial submission",
        "earlier submission",
        "reviewer guidance",
        "154 grid",
        "359.7",
        "109.4",
    ]
    for pat in forbidden:
        hits = [i + 1 for i, ln in enumerate(text.splitlines()) if pat.lower() in ln.lower()]
        assert not hits, f"Residual forbidden pattern '{pat}' found on lines {hits}!"
    print("  [OK] Zero forbidden revision meta-language or stale numbers remain!")

    # Count abstract words
    m = re.search(r"\\begin\{abstract\}(.*?)\\end\{abstract\}", text, flags=re.DOTALL)
    abs_plain = re.sub(r"\\[a-zA-Z]+\*?(?:\[[^\]]*\])?", " ", m.group(1))
    abs_plain = re.sub(r"[{}~$\\]", " ", abs_plain)
    words = [w for w in abs_plain.split() if any(c.isalnum() for c in w)]
    print(f"  [INFO] Tightened Abstract word count: ~{len(words)} words")

    out = text.replace("\n", "\r\n") if had_crlf else text
    TEX_PATH.write_text(out, encoding="utf-8")
    print(f"Successfully updated {TEX_PATH}!")


if __name__ == "__main__":
    main()
