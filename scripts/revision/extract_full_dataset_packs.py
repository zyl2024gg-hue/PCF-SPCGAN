"""Extract FULL-DATASET frozen feature packs + multi-prompt semantic prototypes.

Encodes ALL images in AID (10,000) and NWPU-RESISC45 (31,500) using locally cached:
  1. CLIP-ViT-B/16 (openai/clip-vit-base-patch16)
  2. RemoteCLIP-ViT-B-32 (RemoteCLIP-ViT-B-32.pt)

Also encodes 4 semantic prototype sets per backbone & dataset:
  - llm_v1: original 5 descriptions per class (data/descriptions/*_llm_descriptions.tsv)
  - plain_template: single template "a satellite photo of a {class}"
  - generic_ensemble: 5 generic RS templates without class-specific LLM descriptions
  - llm_v2: independent second 5-description set (data/descriptions/*_descriptions_v2.tsv)

And verifies exact floating-point alignment against the original v1 offline feature packs!
"""

import hashlib
import re
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from transformers import CLIPModel, CLIPProcessor

ROOT = Path(r"D:\zero-shot2")
OUT_DIR = ROOT / "data" / "full_packs"
OUT_DIR.mkdir(parents=True, exist_ok=True)

REMOTECLIP_CKPT = (
    ROOT
    / "checkpoints"
    / "models--chendelong--RemoteCLIP"
    / "snapshots"
    / "bf1d8a3ccf2ddbf7c875705e46373bfe542bce38"
    / "RemoteCLIP-ViT-B-32.pt"
)


def readable_class_name(name: str) -> str:
    if "_" in name:
        return name.replace("_", " ").lower()
    spaced = re.sub(r"(?<!^)(?=[A-Z])", " ", name)
    return spaced.lower()


def load_tsv_descriptions(path: Path) -> dict:
    descs = {}
    with path.open("r", encoding="utf-8") as handle:
        for raw in handle:
            line = raw.strip()
            if not line or line.startswith("#"):
                continue
            cls_name, text = line.split("\t", 1)
            descs.setdefault(cls_name, []).append(text)
    return descs


def build_prompt_sets(class_names, llm_v1_path: Path, llm_v2_path: Path):
    plain = {
        c: [f"a satellite photo of a {readable_class_name(c)}"]
        for c in class_names
    }
    generic = {
        c: [
            f"a satellite photo of a {readable_class_name(c)}.",
            f"an aerial image of a {readable_class_name(c)}.",
            f"a remote sensing scene of a {readable_class_name(c)}.",
            f"a top-down view of a {readable_class_name(c)}.",
            f"high-resolution aerial imagery of a {readable_class_name(c)}.",
        ]
        for c in class_names
    }
    llm_v1 = load_tsv_descriptions(llm_v1_path)
    llm_v2 = load_tsv_descriptions(llm_v2_path)
    for name, d in [("llm_v1", llm_v1), ("llm_v2", llm_v2)]:
        missing = [c for c in class_names if c not in d or not d[c]]
        if missing:
            raise ValueError(f"{name} missing classes: {missing}")
    return {
        "llm_v1": llm_v1,
        "plain_template": plain,
        "generic_ensemble": generic,
        "llm_v2": llm_v2,
    }


def list_dataset_images(image_root: Path):
    suffixes = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
    class_dirs = sorted([p for p in image_root.iterdir() if p.is_dir()])
    class_names = [p.name for p in class_dirs]
    rel_paths = []
    abs_paths = []
    labels = []
    for cid, cdir in enumerate(class_dirs):
        imgs = sorted(p for p in cdir.iterdir() if p.suffix.lower() in suffixes)
        for p in imgs:
            abs_paths.append(p)
            # Match original relative path format: data\AID\Airport\airport_1.jpg
            rel_paths.append(str(p.relative_to(ROOT)))
            labels.append(cid)
    return class_names, abs_paths, rel_paths, torch.tensor(labels, dtype=torch.long)


class SimpleImageDataset(Dataset):
    def __init__(self, paths, transform=None):
        self.paths = paths
        self.transform = transform

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, idx):
        img = Image.open(self.paths[idx]).convert("RGB")
        if self.transform is not None:
            return self.transform(img)
        return img


def as_tensor(output, field):
    if torch.is_tensor(output):
        return output
    if hasattr(output, field) and torch.is_tensor(getattr(output, field)):
        return getattr(output, field)
    if hasattr(output, "pooler_output") and torch.is_tensor(output.pooler_output):
        return output.pooler_output
    raise TypeError(f"Unexpected CLIP output type: {type(output)}")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def extract_clip_vitb16(dataset_name, image_root, llm_v1_path, llm_v2_path, ref_v1_path, out_path, device):
    print(f"\n=== Extracting CLIP-ViT-B/16 FULL pack for {dataset_name} ===", flush=True)
    t0 = time.time()
    class_names, abs_paths, rel_paths, labels = list_dataset_images(image_root)
    prompt_sets = build_prompt_sets(class_names, llm_v1_path, llm_v2_path)

    model_name = "openai/clip-vit-base-patch16"
    model = CLIPModel.from_pretrained(model_name, local_files_only=True).to(device).eval()
    processor = CLIPProcessor.from_pretrained(model_name, local_files_only=True)

    # Encode all 4 prompt sets (matching original encode_texts exactly: normalize each, mean, then normalize)
    attributes_by_prompt = {}
    for pname, descs in prompt_sets.items():
        vecs = []
        for cname in class_names:
            inputs = processor(text=descs[cname], return_tensors="pt", padding=True, truncation=True).to(device)
            with torch.no_grad():
                feats = as_tensor(model.get_text_features(**inputs), "text_embeds")
                feats = F.normalize(feats.float(), p=2, dim=1)
            vecs.append(F.normalize(feats.mean(dim=0, keepdim=True), p=2, dim=1).squeeze(0).cpu())
        attributes_by_prompt[pname] = torch.stack(vecs, dim=0)

    # Encode all images using exact CLIPProcessor preprocessing
    def collate_pil(batch):
        return processor(images=batch, return_tensors="pt")["pixel_values"]

    ds = SimpleImageDataset(abs_paths)
    loader = DataLoader(ds, batch_size=128, shuffle=False, num_workers=0, collate_fn=collate_pil)
    feat_chunks = []
    done = 0
    for pixel_values in loader:
        pixel_values = pixel_values.to(device, non_blocking=True)
        with torch.no_grad():
            feats = as_tensor(model.get_image_features(pixel_values=pixel_values), "image_embeds")
            feats = F.normalize(feats.float(), p=2, dim=1)
        feat_chunks.append(feats.cpu())
        done += pixel_values.size(0)
        if done % 2560 == 0 or done == len(abs_paths):
            print(f"  [CLIP-ViT-B/16 {dataset_name}] {done}/{len(abs_paths)} ({time.time()-t0:.1f}s)", flush=True)
    all_features = torch.cat(feat_chunks, dim=0)

    # Verify against existing v1 feature pack!
    ref = torch.load(ref_v1_path, map_location="cpu")
    path_to_idx = {p.replace("/", "\\"): i for i, p in enumerate(rel_paths)}
    ref_train_idx = [path_to_idx[p.replace("/", "\\")] for p in ref["train_image_paths"]]
    ref_test_idx = [path_to_idx[p.replace("/", "\\")] for p in ref["test_image_paths"]]
    ref_train_feats = F.normalize(ref["train_features"].float(), p=2, dim=1)
    ref_test_feats = F.normalize(ref["test_features"].float(), p=2, dim=1)
    ref_attr = F.normalize(ref["attributes"].float(), p=2, dim=1)
    cos_train = F.cosine_similarity(all_features[ref_train_idx], ref_train_feats, dim=1).min().item()
    cos_test = F.cosine_similarity(all_features[ref_test_idx], ref_test_feats, dim=1).min().item()
    cos_attr = F.cosine_similarity(attributes_by_prompt["llm_v1"], ref_attr, dim=1).min().item()
    print(
        f"  VERIFICATION vs v1 pack: min_cos(train)={cos_train:.6f}, "
        f"min_cos(test)={cos_test:.6f}, min_cos(attr)={cos_attr:.6f}",
        flush=True,
    )
    assert cos_train > 0.9999 and cos_test > 0.9999 and cos_attr > 0.9999, "Mismatch with v1 pack!"

    pack = {
        "dataset": dataset_name,
        "backbone": "CLIP-ViT-B/16",
        "checkpoint": model_name,
        "features": all_features,
        "labels": labels,
        "image_paths": rel_paths,
        "class_names": class_names,
        "attributes_by_prompt": attributes_by_prompt,
        "prompt_texts": prompt_sets,
        "v1_train_indices": ref_train_idx,
        "v1_test_indices": ref_test_idx,
        "v1_seen_classes": list(ref["seen_classes"]),
        "v1_unseen_classes": list(ref["unseen_classes"]),
        "description_sha256": {
            "llm_v1": sha256_file(llm_v1_path),
            "llm_v2": sha256_file(llm_v2_path),
        },
    }
    torch.save(pack, out_path)
    print(f"  Saved {out_path} ({out_path.stat().st_size / 1e6:.1f} MB) in {time.time()-t0:.1f}s", flush=True)


def extract_remoteclip_vitb32(dataset_name, image_root, llm_v1_path, llm_v2_path, ref_v1_path, out_path, device):
    import open_clip

    print(f"\n=== Extracting RemoteCLIP-ViT-B-32 FULL pack for {dataset_name} ===", flush=True)
    t0 = time.time()
    class_names, abs_paths, rel_paths, labels = list_dataset_images(image_root)
    prompt_sets = build_prompt_sets(class_names, llm_v1_path, llm_v2_path)

    model, _, preprocess = open_clip.create_model_and_transforms("ViT-B-32")
    state = torch.load(REMOTECLIP_CKPT, map_location="cpu")
    model.load_state_dict(state, strict=True)
    model = model.to(device).eval()
    tokenizer = open_clip.get_tokenizer("ViT-B-32")

    attributes_by_prompt = {}
    for pname, descs in prompt_sets.items():
        vecs = []
        for cname in class_names:
            tokens = tokenizer(descs[cname]).to(device)
            with torch.no_grad(), torch.autocast(device_type="cuda", enabled=device.startswith("cuda")):
                feats = F.normalize(model.encode_text(tokens), p=2, dim=1)
            vecs.append(F.normalize(feats.float().mean(dim=0, keepdim=True), p=2, dim=1).squeeze(0).cpu())
        attributes_by_prompt[pname] = torch.stack(vecs, dim=0)

    ds = SimpleImageDataset(abs_paths, transform=preprocess)
    loader = DataLoader(ds, batch_size=128, shuffle=False, num_workers=0)
    feat_chunks = []
    done = 0
    for images in loader:
        images = images.to(device, non_blocking=True)
        with torch.no_grad(), torch.autocast(device_type="cuda", enabled=device.startswith("cuda")):
            feats = F.normalize(model.encode_image(images), p=2, dim=1)
        feat_chunks.append(feats.float().cpu())
        done += images.size(0)
        if done % 2560 == 0 or done == len(abs_paths):
            print(f"  [RemoteCLIP-B/32 {dataset_name}] {done}/{len(abs_paths)} ({time.time()-t0:.1f}s)", flush=True)
    all_features = torch.cat(feat_chunks, dim=0)

    ref = torch.load(ref_v1_path, map_location="cpu")
    path_to_idx = {p.replace("/", "\\"): i for i, p in enumerate(rel_paths)}
    ref_train_idx = [path_to_idx[p.replace("/", "\\")] for p in ref["train_image_paths"]]
    ref_test_idx = [path_to_idx[p.replace("/", "\\")] for p in ref["test_image_paths"]]
    ref_train_feats = F.normalize(ref["train_features"].float(), p=2, dim=1)
    ref_test_feats = F.normalize(ref["test_features"].float(), p=2, dim=1)
    ref_attr = F.normalize(ref["attributes"].float(), p=2, dim=1)
    cos_train = F.cosine_similarity(all_features[ref_train_idx], ref_train_feats, dim=1).min().item()
    cos_test = F.cosine_similarity(all_features[ref_test_idx], ref_test_feats, dim=1).min().item()
    cos_attr = F.cosine_similarity(attributes_by_prompt["llm_v1"], ref_attr, dim=1).min().item()
    print(
        f"  VERIFICATION vs v1 RemoteCLIP pack: min_cos(train)={cos_train:.6f}, "
        f"min_cos(test)={cos_test:.6f}, min_cos(attr)={cos_attr:.6f}",
        flush=True,
    )
    assert cos_train > 0.9995 and cos_test > 0.9995 and cos_attr > 0.9995, "Mismatch with v1 RemoteCLIP pack!"

    pack = {
        "dataset": dataset_name,
        "backbone": "RemoteCLIP-ViT-B-32",
        "checkpoint": str(REMOTECLIP_CKPT.relative_to(ROOT)),
        "checkpoint_sha256": sha256_file(REMOTECLIP_CKPT),
        "features": all_features,
        "labels": labels,
        "image_paths": rel_paths,
        "class_names": class_names,
        "attributes_by_prompt": attributes_by_prompt,
        "prompt_texts": prompt_sets,
        "v1_train_indices": ref_train_idx,
        "v1_test_indices": ref_test_idx,
        "v1_seen_classes": list(ref["seen_classes"]),
        "v1_unseen_classes": list(ref["unseen_classes"]),
        "description_sha256": {
            "llm_v1": sha256_file(llm_v1_path),
            "llm_v2": sha256_file(llm_v2_path),
        },
    }
    torch.save(pack, out_path)
    print(f"  Saved {out_path} ({out_path.stat().st_size / 1e6:.1f} MB) in {time.time()-t0:.1f}s", flush=True)


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")
    configs = [
        (
            "AID",
            ROOT / "data" / "AID",
            ROOT / "data" / "descriptions" / "aid_llm_descriptions.tsv",
            ROOT / "data" / "descriptions" / "aid_descriptions_v2.tsv",
            ROOT / "data" / "aid_offline_features.pth",
            ROOT / "data" / "aid_remoteclip_vitb32_features.pth",
            OUT_DIR / "aid_clip_vitb16_full.pth",
            OUT_DIR / "aid_remoteclip_vitb32_full.pth",
        ),
        (
            "NWPU-RESISC45",
            ROOT / "data" / "NWPU-RESISC45",
            ROOT / "data" / "descriptions" / "nwpu_llm_descriptions.tsv",
            ROOT / "data" / "descriptions" / "nwpu_descriptions_v2.tsv",
            ROOT / "data" / "nwpu_resisc45_offline_features.pth",
            ROOT / "data" / "nwpu_resisc45_remoteclip_vitb32_features.pth",
            OUT_DIR / "nwpu_clip_vitb16_full.pth",
            OUT_DIR / "nwpu_remoteclip_vitb32_full.pth",
        ),
    ]
    for ds, img_root, v1_tsv, v2_tsv, ref_clip, ref_rclip, out_clip, out_rclip in configs:
        if not out_clip.exists():
            extract_clip_vitb16(ds, img_root, v1_tsv, v2_tsv, ref_clip, out_clip, device)
        else:
            print(f"Already exists: {out_clip}")
        if not out_rclip.exists():
            extract_remoteclip_vitb32(ds, img_root, v1_tsv, v2_tsv, ref_rclip, out_rclip, device)
        else:
            print(f"Already exists: {out_rclip}")


if __name__ == "__main__":
    main()
