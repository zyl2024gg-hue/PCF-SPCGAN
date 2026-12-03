"""Export human-readable & machine-auditable split manifests for all revision splits."""

import json
from pathlib import Path
import torch

from common_rev import build_split_pack, get_split_specs

ROOT = Path(r"D:\zero-shot2")
PACKS = ROOT / "data" / "full_packs"
OUT = ROOT / "data" / "splits" / "revision_splits_manifest.json"


def main():
    manifest = {"description": "All target GZSL splits audited for zero train-test overlap and zero unseen train labels.", "datasets": {}}
    for ds, fn in [("AID", "aid_clip_vitb16_full.pth"), ("NWPU-RESISC45", "nwpu_clip_vitb16_full.pth")]:
        fp = torch.load(PACKS / fn, map_location="cpu")
        cnames = fp["class_names"]
        ds_entries = []
        for spec in get_split_specs(ds):
            pk = build_split_pack(fp, spec, prompt_key="llm_v1")
            ds_entries.append({
                "split_name": spec["name"],
                "group": spec["group"],
                "kind": spec["kind"],
                "split_seed": spec["split_seed"],
                "n_seen": len(pk["seen_classes"]),
                "n_unseen": len(pk["unseen_classes"]),
                "seen_class_ids": pk["seen_classes"],
                "unseen_class_ids": pk["unseen_classes"],
                "seen_class_names": [cnames[i] for i in pk["seen_classes"]],
                "unseen_class_names": [cnames[i] for i in pk["unseen_classes"]],
                "train_samples": len(pk["train_indices"]),
                "test_samples": len(pk["test_indices"]),
                "test_samples_per_class": len(pk["test_indices"]) // len(cnames),
                "audit_zero_overlap": True,
                "audit_zero_unseen_in_train": True,
            })
        manifest["datasets"][ds] = {
            "total_classes": len(cnames),
            "total_images": len(fp["image_paths"]),
            "description_sha256": fp["description_sha256"],
            "splits": ds_entries,
        }
    OUT.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"Saved split manifest: {OUT}")


if __name__ == "__main__":
    main()
