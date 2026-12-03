from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import Dataset


@dataclass(frozen=True)
class DatasetProtocol:
    name: str
    total_classes: int
    seen_classes: int
    unseen_classes: int
    train_per_seen: int
    test_per_class: int


DATASET_PROTOCOLS = {
    "NWPU-RESISC45": DatasetProtocol(
        name="NWPU-RESISC45",
        total_classes=45,
        seen_classes=35,
        unseen_classes=10,
        train_per_seen=500,
        test_per_class=100,
    ),
    "AID": DatasetProtocol(
        name="AID",
        total_classes=30,
        seen_classes=24,
        unseen_classes=6,
        train_per_seen=400,
        test_per_class=100,
    ),
}


class FeatureDataset(Dataset):
    def __init__(self, features, labels, attributes):
        """
        Feature dataset for offline GZSL training.

        features: visual feature matrix, shape [N, D_x]
        labels: class indices, shape [N]
        attributes: class semantic vectors, shape [num_classes, D_a]
        """
        self.features = features.float()
        self.labels = labels.long()
        self.attributes = attributes.float()

    def __len__(self):
        return len(self.features)

    def __getitem__(self, idx):
        label = self.labels[idx]
        feature = self.features[idx]
        attribute = self.attributes[label]
        return feature, label, attribute


def protocol_for(dataset_name):
    key = dataset_name.upper()
    for name, protocol in DATASET_PROTOCOLS.items():
        if name.upper() == key:
            return protocol
    choices = ", ".join(DATASET_PROTOCOLS)
    raise ValueError(f"Unknown dataset '{dataset_name}'. Available protocols: {choices}")


def expected_feature_path(data_dir, dataset_name):
    safe_name = dataset_name.lower().replace("-", "_")
    return Path(data_dir) / f"{safe_name}_offline_features.pth"


def load_offline_feature_pack(path):
    """
    Load a frozen feature pack produced by CLIP/RemoteCLIP.

    Expected keys:
      train_features, train_labels, test_features, test_labels, attributes

    Optional keys:
      seen_classes, unseen_classes, class_names, semantic_prompts
    """
    pack = torch.load(path, map_location="cpu")
    required = {
        "train_features",
        "train_labels",
        "test_features",
        "test_labels",
        "attributes",
    }
    missing = required.difference(pack)
    if missing:
        missing_keys = ", ".join(sorted(missing))
        raise KeyError(f"Offline feature pack is missing keys: {missing_keys}")

    train_features = F.normalize(pack["train_features"].float(), p=2, dim=1)
    test_features = F.normalize(pack["test_features"].float(), p=2, dim=1)
    attributes = F.normalize(pack["attributes"].float(), p=2, dim=1)

    manual_attributes = pack.get("manual_attributes")
    if manual_attributes is not None:
        manual_attributes = F.normalize(manual_attributes.float(), p=2, dim=1)

    rsgpt_attributes = pack.get("rsgpt_attributes")
    if rsgpt_attributes is not None:
        rsgpt_attributes = F.normalize(rsgpt_attributes.float(), p=2, dim=1)

    normalized = {
        "train_features": train_features,
        "train_labels": pack["train_labels"].long(),
        "test_features": test_features,
        "test_labels": pack["test_labels"].long(),
        "attributes": attributes,
        "manual_attributes": manual_attributes,
        "rsgpt_attributes": rsgpt_attributes,
        "seen_classes": list(pack.get("seen_classes", [])),
        "unseen_classes": list(pack.get("unseen_classes", [])),
        "class_names": list(pack.get("class_names", [])),
        "semantic_prompts": pack.get("semantic_prompts", {}),
        "split_summary": pack.get("split_summary", []),
        "train_image_paths": list(pack.get("train_image_paths", [])),
        "test_image_paths": list(pack.get("test_image_paths", [])),
        "source": str(path),
        "is_synthetic": False,
        "backbone": pack.get("backbone", "unknown"),
        "checkpoint": pack.get("checkpoint", ""),
        "reference_pack": pack.get("reference_pack", ""),
    }
    return normalized


def validate_proposed_split(pack, seen_classes, unseen_classes, protocol):
    seen_set = set(int(c) for c in seen_classes)
    unseen_set = set(int(c) for c in unseen_classes)
    train_label_set = set(int(c) for c in pack["train_labels"].unique().tolist())

    overlap = seen_set.intersection(unseen_set)
    if overlap:
        raise ValueError(f"Seen/unseen split overlaps: {sorted(overlap)}")

    leaked = train_label_set.intersection(unseen_set)
    if leaked:
        raise ValueError(
            "Data leakage detected: unseen classes appear in GAN training labels "
            f"{sorted(leaked)}"
        )

    train_paths = set(pack.get("train_image_paths", []))
    test_paths = set(pack.get("test_image_paths", []))
    overlapped_paths = train_paths.intersection(test_paths)
    if overlapped_paths:
        sample = sorted(overlapped_paths)[:5]
        raise ValueError(
            "Data leakage detected: images appear in both train and test splits "
            f"{sample}"
        )

    if len(seen_set) != protocol.seen_classes:
        raise ValueError(
            f"{protocol.name} requires {protocol.seen_classes} seen classes, "
            f"got {len(seen_set)}"
        )
    if len(unseen_set) != protocol.unseen_classes:
        raise ValueError(
            f"{protocol.name} requires {protocol.unseen_classes} unseen classes, "
            f"got {len(unseen_set)}"
        )
    if pack["attributes"].size(0) != protocol.total_classes:
        raise ValueError(
            f"{protocol.name} requires {protocol.total_classes} semantic vectors, "
            f"got {pack['attributes'].size(0)}"
        )


def simulate_offline_features(
    protocol,
    semantic_dim=512,
    visual_dim=512,
    seed=7,
):
    """
    Create a deterministic offline-feature-shaped pack for pipeline verification.

    This does not replace real CLIP/RemoteCLIP features; it mirrors the PS protocol
    so training, ablation, and metric code can be checked before assets are ready.
    """
    generator = torch.Generator().manual_seed(seed)
    attributes = torch.randn(protocol.total_classes, semantic_dim, generator=generator)
    projector = torch.randn(semantic_dim, visual_dim, generator=generator)
    projector = torch.nn.functional.normalize(projector, dim=0)

    seen_classes = list(range(protocol.seen_classes))
    unseen_classes = list(range(protocol.seen_classes, protocol.total_classes))

    def make_features(classes, samples_per_class, noise_scale):
        features = []
        labels = []
        for class_id in classes:
            center = attributes[class_id].matmul(projector)
            center = torch.nn.functional.normalize(center, dim=0)
            noise = noise_scale * torch.randn(
                samples_per_class, visual_dim, generator=generator
            )
            class_features = F.normalize(center.unsqueeze(0) + noise, p=2, dim=1)
            features.append(class_features)
            labels.extend([class_id] * samples_per_class)
        return torch.cat(features, dim=0), torch.tensor(labels, dtype=torch.long)

    train_features, train_labels = make_features(
        seen_classes, protocol.train_per_seen, noise_scale=0.35
    )
    test_features, test_labels = make_features(
        list(range(protocol.total_classes)), protocol.test_per_class, noise_scale=0.35
    )

    return {
        "train_features": train_features,
        "train_labels": train_labels,
        "test_features": test_features,
        "test_labels": test_labels,
        "attributes": F.normalize(attributes, p=2, dim=1),
        "manual_attributes": None,
        "rsgpt_attributes": attributes,
        "seen_classes": seen_classes,
        "unseen_classes": unseen_classes,
        "class_names": [f"class_{i:02d}" for i in range(protocol.total_classes)],
        "semantic_prompts": {},
        "source": "deterministic_simulation",
        "is_synthetic": True,
    }


def prepare_feature_pack(
    dataset_name,
    data_dir="data",
    semantic_dim=512,
    visual_dim=512,
    seed=7,
    allow_simulated=True,
):
    protocol = protocol_for(dataset_name)
    path = expected_feature_path(data_dir, protocol.name)

    if path.exists():
        pack = load_offline_feature_pack(path)
        seen_classes = pack["seen_classes"] or list(range(protocol.seen_classes))
        unseen_classes = pack["unseen_classes"] or list(
            range(protocol.seen_classes, protocol.total_classes)
        )
        pack["seen_classes"] = seen_classes
        pack["unseen_classes"] = unseen_classes
    elif allow_simulated:
        pack = simulate_offline_features(protocol, semantic_dim, visual_dim, seed)
    else:
        raise FileNotFoundError(
            f"Offline feature pack not found: {path}. "
            "Create it with CLIP/RemoteCLIP extraction first."
        )

    validate_proposed_split(
        pack,
        pack["seen_classes"],
        pack["unseen_classes"],
        protocol,
    )
    return pack, protocol, path


def generate_synthetic_data(generator, classes, attributes, n_samples_per_class, noise_dim, device):
    """Generate pseudo visual features for the requested classes."""
    generator.eval()
    syn_features = []
    syn_labels = []

    if n_samples_per_class <= 0:
        visual_dim = generator.net[-1].out_features
        return (
            torch.empty(0, visual_dim, device=device),
            torch.empty(0, dtype=torch.long, device=device),
        )

    with torch.no_grad():
        for class_id in classes:
            attr = attributes[class_id].unsqueeze(0).repeat(n_samples_per_class, 1).to(device)
            noise = torch.randn(n_samples_per_class, noise_dim, device=device)
            fake_feat = F.normalize(generator(noise, attr), p=2, dim=1)

            syn_features.append(fake_feat.cpu())
            syn_labels.extend([class_id] * n_samples_per_class)

    syn_features = torch.cat(syn_features, dim=0)
    syn_labels = torch.tensor(syn_labels, dtype=torch.long)

    return syn_features.to(device), syn_labels.to(device)
