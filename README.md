# PCF-SPCGAN Reproducibility Archive

Companion reproducibility archive for:
> **Proxy-Calibrated Prototype Fusion for Generalized Zero-Shot Remote Sensing Scene Classification** (*Geocarto International*)

## Contents
- `src/`: Core PyTorch implementation of generator/discriminator (`model.py`), structural & contrastive losses (`losses.py`), classifier (`classifier.py`), feature dataset utilities (`dataset.py`), and GZSL baselines (`baselines.py`).
- `scripts/revision/`: End-to-end experiment scripts reproducing all multi-split benchmarks (Exp 1), structural-loss geometry & modality-gap diagnostics (Exp 2), 10-seed key-module ablations & exact statistical tests (Exp 3), proxy-$H$ surface / transferability / decoupled-$\gamma$ / temperature-$T$ ablations (Exp 4), hyperparameter sensitivity & wall-clock profiling (Exp 5), 4-prompt description sensitivity (Exp 6), 10-seed confusion matrices & t-SNE bundles (Exp 7), and publication figures (`make_fig1_architecture.py`, `make_revision_figures.py`).
- `data/splits/`: Audited JSON split manifests (`aid_local_gzsl_v1.json`, `nwpu_resisc45_local_gzsl_v1.json`, `revision_splits_manifest.json`) documenting every seen/unseen class split and train/test image assignment with zero train--test overlap and zero unseen labels in training.
- `data/descriptions/`: Complete TSV class-description files used for semantic prototypes — `aid_llm_descriptions.tsv` and `nwpu_llm_descriptions.tsv` (`llm_v1`, LLM-assisted prior to all evaluations), and `aid_descriptions_v2.tsv` and `nwpu_descriptions_v2.tsv` (`llm_v2`, written directly by the authors from category names alone in December 2026 without inspecting test imagery or error logs).
- `metadata/feature_packs_metadata.json`: Exact HuggingFace checkpoint commits, preprocessing specification, tensor shapes, and SHA-256 digests for all feature packs, description files, and split manifests.
- `outputs/revision/`: Machine-readable JSON results and consolidated report (`MASTER_REVISION_RESULTS.md`).

## Frozen Encoder Checkpoints
- **CLIP-ViT-B/16**: `openai/clip-vit-base-patch16`, HuggingFace commit `57c216476eefef5ab752ec549e440a49ae4ae5f3`.
- **RemoteCLIP-ViT-B/32**: `chendelong/RemoteCLIP`, HuggingFace commit `bf1d8a3ccf2ddbf7c875705e46373bfe542bce38`, file `RemoteCLIP-ViT-B-32.pt` (SHA-256: `60014e395d930a3f2963d1d89c8522bf4ad56775571e4356e866864789af85c4`).

## Reproduction Steps
1. Download the public **AID** (`https://captain-whu.github.io/AID/`) and **NWPU-RESISC45** (`http://www.escience.cn/people/JunweiHan/NWPU-RESISC45.html`) datasets under `data/AID` and `data/NWPU-RESISC45`.
2. Extract full-dataset frozen feature packs (and verify SHA-256 against `metadata/feature_packs_metadata.json`):
   ```bash
   python scripts/revision/extract_full_dataset_packs.py
   ```
3. Run the complete revision benchmark suite (Experiments 1--7):
   ```bash
   python scripts/revision/run_master_revision.py --phases p1_aid_clip,p1_nwpu_clip,p1_aid_rclip,p1_nwpu_rclip,p2_exp2_aid,p2_exp2_nwpu,p3_exp5,p3_exp6
   ```
4. Summarize metrics and regenerate publication figures:
   ```bash
   python scripts/revision/summarize_all_revision_results.py
   python scripts/revision/make_fig1_architecture.py
   python scripts/revision/make_revision_figures.py
   ```
