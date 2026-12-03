"""Assemble a clean, self-contained Reproducibility Archive for Zenodo / GitHub archival (R2 Major #14).

Packages:
  - README.md (checkpoint hashes, environment, reproduction commands, SHA-256 digests)
  - requirements.txt
  - src/ (core model, losses, classifier, dataset, baselines)
  - scripts/revision/ (all revision experiment, stats, figure, and table scripts)
  - data/splits/ (v1 + revision multi-split JSON manifests)
  - data/descriptions/ (llm_v1 and llm_v2 TSVs for AID & NWPU-RESISC45)
  - metadata/feature_packs_metadata.json (full SHA-256, tensor shapes, checkpoint IDs)
  - outputs/revision/ (all JSON/CSV summary artifacts & MASTER_REVISION_RESULTS.md)
"""

import hashlib
import json
import shutil
from pathlib import Path

import torch

ROOT = Path(r"D:\zero-shot2")
ARCHIVE = ROOT / "release_archive"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def copy_tree_clean(src: Path, dst: Path, ignore_patterns=("__pycache__", "*.pyc", "*.pth", "*.pt", "*.npy")):
    if dst.exists():
        shutil.rmtree(dst)
    shutil.copytree(src, dst, ignore=shutil.ignore_patterns(*ignore_patterns))


def main():
    if ARCHIVE.exists():
        shutil.rmtree(ARCHIVE)
    ARCHIVE.mkdir(parents=True, exist_ok=True)

    # 1. Code
    copy_tree_clean(ROOT / "src", ARCHIVE / "src")
    copy_tree_clean(ROOT / "scripts" / "revision", ARCHIVE / "scripts" / "revision")

    # 2. Splits & Descriptions
    copy_tree_clean(ROOT / "data" / "splits", ARCHIVE / "data" / "splits")
    copy_tree_clean(ROOT / "data" / "descriptions", ARCHIVE / "data" / "descriptions")

    # 3. Revision outputs (JSON/CSV/MD only, excluding large .pt/.npy diagnostic tensors)
    if (ROOT / "outputs" / "revision").exists():
        copy_tree_clean(
            ROOT / "outputs" / "revision",
            ARCHIVE / "outputs" / "revision",
            ignore_patterns=("__pycache__", "*.pt", "*.pth", "*.npy", "*.flag"),
        )

    # 4. Feature-pack metadata (checkpoint provenance + SHA-256 digests)
    meta_dir = ARCHIVE / "metadata"
    meta_dir.mkdir(parents=True, exist_ok=True)

    pack_meta = {
        "checkpoints": {
            "CLIP-ViT-B/16": {
                "repo_id": "openai/clip-vit-base-patch16",
                "huggingface_revision": "57c216476eefef5ab752ec549e440a49ae4ae5f3",
                "feature_dim": 512,
                "preprocessing": "CLIPImageProcessor default (resize shortest edge 224, center crop 224, RGB CLIP normalization)",
            },
            "RemoteCLIP-ViT-B/32": {
                "repo_id": "chendelong/RemoteCLIP",
                "huggingface_revision": "bf1d8a3ccf2ddbf7c875705e46373bfe542bce38",
                "filename": "RemoteCLIP-ViT-B-32.pt",
                "file_size_bytes": 605208421,
                "sha256": "60014e395d930a3f2963d1d89c8522bf4ad56775571e4356e866864789af85c4",
                "feature_dim": 512,
                "preprocessing": "open_clip ViT-B-32 default validation transform",
            },
        },
        "description_files_sha256": {
            p.name: sha256_file(p)
            for p in sorted((ROOT / "data" / "descriptions").glob("*.tsv"))
        },
        "split_manifests_sha256": {
            p.name: sha256_file(p)
            for p in sorted((ROOT / "data" / "splits").glob("*.json"))
        },
        "feature_packs": {},
    }

    for p in sorted((ROOT / "data" / "full_packs").glob("*.pth")):
        d = torch.load(p, map_location="cpu")
        pack_meta["feature_packs"][p.name] = {
            "dataset": d.get("dataset"),
            "backbone": d.get("backbone"),
            "num_images": int(d["features"].shape[0]),
            "feature_dim": int(d["features"].shape[1]),
            "num_classes": len(d["class_names"]),
            "prompt_sets": sorted(list(d["attributes_by_prompt"].keys())),
            "file_size_bytes": p.stat().st_size,
            "sha256": sha256_file(p),
        }

    (meta_dir / "feature_packs_metadata.json").write_text(
        json.dumps(pack_meta, indent=2), encoding="utf-8"
    )

    # 5. Requirements
    (ARCHIVE / "requirements.txt").write_text(
        "\n".join([
            "torch>=2.10.0",
            "numpy>=2.2.0",
            "scipy>=1.15.0",
            "scikit-learn>=1.5.0",
            "matplotlib>=3.9.0",
            "transformers>=5.0.0",
            "open-clip-torch>=3.0.0",
            "pillow>=10.0.0",
        ]) + "\n",
        encoding="utf-8",
    )

    # 6. README.md
    readme = r"""# PCF-SPCGAN Reproducibility Archive

Companion reproducibility archive for:
> **Proxy-Calibrated Prototype Fusion for Generalized Zero-Shot Remote Sensing Scene Classification** (*Geocarto International*)

## Contents
- `src/`: Core PyTorch implementation of generator/discriminator (`model.py`), structural & contrastive losses (`losses.py`), classifier (`classifier.py`), feature dataset utilities (`dataset.py`), and GZSL baselines (`baselines.py`).
- `scripts/revision/`: End-to-end experiment scripts reproducing all multi-split benchmarks (Exp 1), structural-loss geometry & modality-gap diagnostics (Exp 2), 10-seed key-module ablations & exact statistical tests (Exp 3), proxy-$H$ surface / transferability / decoupled-$\gamma$ / temperature-$T$ ablations (Exp 4), hyperparameter sensitivity & wall-clock profiling (Exp 5), 4-prompt description sensitivity (Exp 6), 10-seed confusion matrices & t-SNE bundles (Exp 7), and publication figures (`make_fig1_architecture.py`, `make_revision_figures.py`).
- `data/splits/`: Audited JSON split manifests (`aid_local_gzsl_v1.json`, `nwpu_resisc45_local_gzsl_v1.json`, `revision_splits_manifest.json`) documenting every seen/unseen class split and train/test image assignment with zero train--test overlap and zero unseen labels in training.
- `data/descriptions/`: Complete TSV description files (`aid_llm_descriptions.tsv`, `nwpu_llm_descriptions.tsv`, `aid_descriptions_v2.tsv`, `nwpu_descriptions_v2.tsv`) used for semantic prototypes.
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
"""
    (ARCHIVE / "README.md").write_text(readme, encoding="utf-8")

    # Create a clean zip ready for direct Zenodo/GitHub release upload
    zip_base = ROOT / "PCF_SPCGAN_Reproducibility_Archive"
    shutil.make_archive(str(zip_base), "zip", root_dir=ARCHIVE)
    zip_path = Path(f"{zip_base}.zip")
    print(f"Built reproducibility archive at {ARCHIVE} and {zip_path} ({zip_path.stat().st_size / 1e6:.2f} MB)")


if __name__ == "__main__":
    main()
