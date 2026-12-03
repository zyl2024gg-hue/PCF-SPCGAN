"""Shared zero-leakage utilities for Geocarto International Major Revision experiments."""

import json
import math
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader

import sys
ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.classifier import SimpleClassifier, train_classifier
from src.dataset import FeatureDataset, generate_synthetic_data
from src.losses import (
    calc_contrastive_loss,
    calc_gradient_penalty,
    calc_structural_preservation_loss,
)
from src.model import Discriminator, Generator


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# ---------------------------------------------------------------------------
# 1. Multi-Split Construction & Auditing
# ---------------------------------------------------------------------------

def get_split_specs(dataset_name: str):
    """Return canonical revision splits: v1_lex + 5 random splits (+ 25/5 for AID)."""
    if dataset_name == "AID":
        specs = [
            {"name": "v1_lex_24_6", "kind": "v1_lex", "n_seen": 24, "n_unseen": 6, "split_seed": 0, "group": "24/6_v1"},
            {"name": "rand_24_6_s101", "kind": "random", "n_seen": 24, "n_unseen": 6, "split_seed": 101, "group": "24/6_rand"},
            {"name": "rand_24_6_s202", "kind": "random", "n_seen": 24, "n_unseen": 6, "split_seed": 202, "group": "24/6_rand"},
            {"name": "rand_24_6_s303", "kind": "random", "n_seen": 24, "n_unseen": 6, "split_seed": 303, "group": "24/6_rand"},
            {"name": "rand_24_6_s404", "kind": "random", "n_seen": 24, "n_unseen": 6, "split_seed": 404, "group": "24/6_rand"},
            {"name": "rand_24_6_s505", "kind": "random", "n_seen": 24, "n_unseen": 6, "split_seed": 505, "group": "24/6_rand"},
            {"name": "rand_25_5_s101", "kind": "random", "n_seen": 25, "n_unseen": 5, "split_seed": 1101, "group": "25/5_rand"},
            {"name": "rand_25_5_s202", "kind": "random", "n_seen": 25, "n_unseen": 5, "split_seed": 1202, "group": "25/5_rand"},
            {"name": "rand_25_5_s303", "kind": "random", "n_seen": 25, "n_unseen": 5, "split_seed": 1303, "group": "25/5_rand"},
            {"name": "rand_25_5_s404", "kind": "random", "n_seen": 25, "n_unseen": 5, "split_seed": 1404, "group": "25/5_rand"},
            {"name": "rand_25_5_s505", "kind": "random", "n_seen": 25, "n_unseen": 5, "split_seed": 1505, "group": "25/5_rand"},
        ]
    elif dataset_name == "NWPU-RESISC45":
        specs = [
            {"name": "v1_lex_35_10", "kind": "v1_lex", "n_seen": 35, "n_unseen": 10, "split_seed": 0, "group": "35/10_v1"},
            {"name": "rand_35_10_s101", "kind": "random", "n_seen": 35, "n_unseen": 10, "split_seed": 101, "group": "35/10_rand"},
            {"name": "rand_35_10_s202", "kind": "random", "n_seen": 35, "n_unseen": 10, "split_seed": 202, "group": "35/10_rand"},
            {"name": "rand_35_10_s303", "kind": "random", "n_seen": 35, "n_unseen": 10, "split_seed": 303, "group": "35/10_rand"},
            {"name": "rand_35_10_s404", "kind": "random", "n_seen": 35, "n_unseen": 10, "split_seed": 404, "group": "35/10_rand"},
            {"name": "rand_35_10_s505", "kind": "random", "n_seen": 35, "n_unseen": 10, "split_seed": 505, "group": "35/10_rand"},
        ]
    else:
        raise ValueError(f"Unknown dataset: {dataset_name}")
    return specs


def build_split_pack(full_pack: dict, spec: dict, prompt_key: str = "llm_v1"):
    """Construct a verified zero-leakage GZSL pack from a full-dataset feature pack."""
    all_features = F.normalize(full_pack["features"].float(), p=2, dim=1)
    all_labels = full_pack["labels"].long()
    class_names = list(full_pack["class_names"])
    num_classes = len(class_names)
    attributes = F.normalize(full_pack["attributes_by_prompt"][prompt_key].float(), p=2, dim=1)
    dataset_name = full_pack["dataset"]

    if spec["kind"] == "v1_lex":
        seen_classes = list(full_pack["v1_seen_classes"])
        unseen_classes = list(full_pack["v1_unseen_classes"])
        train_idx = list(full_pack["v1_train_indices"])
        test_idx = list(full_pack["v1_test_indices"])
    else:
        rng_cls = random.Random(spec["split_seed"])
        perm = list(range(num_classes))
        rng_cls.shuffle(perm)
        seen_classes = sorted(perm[: spec["n_seen"]])
        unseen_classes = sorted(perm[spec["n_seen"] :])
        assert len(seen_classes) == spec["n_seen"] and len(unseen_classes) == spec["n_unseen"]

        train_per_seen = 400 if dataset_name == "AID" else 500
        test_per_class = 100
        seen_set = set(seen_classes)

        train_idx = []
        test_idx = []
        labels_np = all_labels.numpy()
        for cid in range(num_classes):
            c_indices = np.where(labels_np == cid)[0].tolist()
            # Deterministic per-class image shuffle (same seed=7 per class for fair cross-split image selection)
            rng_img = random.Random(spec["split_seed"] * 100 + cid + 7)
            rng_img.shuffle(c_indices)
            if cid in seen_set:
                n_test = min(test_per_class, max(1, len(c_indices) - 1))
                n_train = min(train_per_seen, len(c_indices) - n_test)
                train_idx.extend(c_indices[:n_train])
                test_idx.extend(c_indices[n_train : n_train + n_test])
            else:
                n_test = min(test_per_class, len(c_indices))
                test_idx.extend(c_indices[:n_test])

    # Strict audit: zero overlap, zero unseen train labels, balanced test
    seen_set = set(seen_classes)
    unseen_set = set(unseen_classes)
    assert seen_set.isdisjoint(unseen_set), "Seen/unseen overlap!"
    assert set(train_idx).isdisjoint(set(test_idx)), "Train/test image overlap!"
    train_labels = all_labels[train_idx]
    test_labels = all_labels[test_idx]
    train_label_set = set(train_labels.unique().tolist())
    assert train_label_set.isdisjoint(unseen_set), "Unseen labels leaked into training!"
    assert train_label_set == seen_set, "Some seen classes missing in training!"

    return {
        "dataset": dataset_name,
        "backbone": full_pack["backbone"],
        "split_name": spec["name"],
        "prompt_key": prompt_key,
        "train_features": all_features[train_idx],
        "train_labels": train_labels,
        "test_features": all_features[test_idx],
        "test_labels": test_labels,
        "attributes": attributes,
        "seen_classes": seen_classes,
        "unseen_classes": unseen_classes,
        "class_names": class_names,
        "train_indices": train_idx,
        "test_indices": test_idx,
    }


def make_seen_only_proxy_pack(pack: dict, val_class_fraction: float = 0.2, split_seed: int = 7, holdout_seen_img_frac: float = 0.2):
    """Build a STRICT seen-only proxy split with disjoint proxy-train and proxy-val images.

    - Holds out `val_class_fraction` of official seen classes as proxy-unseen.
    - For proxy-seen classes, holds out `holdout_seen_img_frac` of their training images
      as proxy-val seen images (zero image overlap between proxy_train and proxy_val!).
    - For proxy-unseen classes, uses their training images as proxy-val unseen images
      (zero proxy-unseen images appear in proxy_train!).
    - Official test_features / test_labels and official unseen classes NEVER enter here!
    """
    seen_classes = list(pack["seen_classes"])
    rng = random.Random(split_seed)
    shuffled = list(seen_classes)
    rng.shuffle(shuffled)
    n_proxy_unseen = max(1, round(len(shuffled) * val_class_fraction))
    proxy_unseen = sorted(shuffled[:n_proxy_unseen])
    proxy_seen = sorted(shuffled[n_proxy_unseen:])
    proxy_seen_set = set(proxy_seen)
    proxy_unseen_set = set(proxy_unseen)

    train_feats = pack["train_features"]
    train_labels = pack["train_labels"]
    labels_np = train_labels.numpy()

    p_train_idx = []
    p_val_idx = []
    for cid in proxy_seen:
        c_idx = np.where(labels_np == cid)[0].tolist()
        rng_img = random.Random(split_seed * 1000 + cid)
        rng_img.shuffle(c_idx)
        n_val = max(1, round(len(c_idx) * holdout_seen_img_frac))
        p_val_idx.extend(c_idx[:n_val])
        p_train_idx.extend(c_idx[n_val:])

    for cid in proxy_unseen:
        c_idx = np.where(labels_np == cid)[0].tolist()
        p_val_idx.extend(c_idx)

    assert set(p_train_idx).isdisjoint(set(p_val_idx)), "Proxy train/val image overlap!"
    p_train_labels = train_labels[p_train_idx]
    assert set(p_train_labels.unique().tolist()).isdisjoint(proxy_unseen_set), "Proxy unseen leaked!"

    # Mask out official unseen classes by restricting evaluation class set to proxy_seen U proxy_unseen!
    # Wait: keep full attribute table indices, but restrict scoring/predictions strictly to proxy_all = seen_classes!
    proxy_pack = {
        "dataset": pack["dataset"],
        "backbone": pack["backbone"],
        "split_name": f"{pack['split_name']}_proxy{split_seed}",
        "prompt_key": pack["prompt_key"],
        "train_features": train_feats[p_train_idx],
        "train_labels": p_train_labels,
        "test_features": train_feats[p_val_idx],
        "test_labels": train_labels[p_val_idx],
        "attributes": pack["attributes"],
        "seen_classes": proxy_seen,
        "unseen_classes": proxy_unseen,
        "active_classes": sorted(proxy_seen + proxy_unseen),  # official unseen excluded!
        "class_names": pack["class_names"],
    }
    return proxy_pack


# ---------------------------------------------------------------------------
# 2. Exact Metrics: Macro-S, Macro-U, H, Conventional ZSL_U, Exact AUSUC
# ---------------------------------------------------------------------------

def macro_seen_unseen_accuracy(preds: torch.Tensor, labels: torch.Tensor, seen_classes, unseen_classes):
    """Class-averaged (macro) S, U, and H. Identical to per-image when test classes are balanced."""
    preds_np = preds.detach().cpu().numpy()
    labels_np = labels.detach().cpu().numpy()

    seen_accs = []
    for c in seen_classes:
        mask = labels_np == int(c)
        if mask.any():
            seen_accs.append(float((preds_np[mask] == int(c)).mean()))
    unseen_accs = []
    for c in unseen_classes:
        mask = labels_np == int(c)
        if mask.any():
            unseen_accs.append(float((preds_np[mask] == int(c)).mean()))

    s_acc = float(np.mean(seen_accs)) if seen_accs else 0.0
    u_acc = float(np.mean(unseen_accs)) if unseen_accs else 0.0
    h_acc = 2.0 * s_acc * u_acc / (s_acc + u_acc) if (s_acc + u_acc) > 0 else 0.0
    return s_acc * 100.0, u_acc * 100.0, h_acc * 100.0


def mask_inactive_classes(scores: torch.Tensor, active_classes):
    """Mask columns outside active_classes to -inf (crucial on seen-only proxy splits!)."""
    if active_classes is None or len(active_classes) == scores.size(1):
        return scores
    out = torch.full_like(scores, -1e9)
    idx = torch.tensor(list(active_classes), device=scores.device, dtype=torch.long)
    out[:, idx] = scores[:, idx]
    return out


def compute_zsl_unseen_only(scores: torch.Tensor, labels: torch.Tensor, unseen_classes):
    """Conventional ZSL top-1 class-averaged accuracy restricted to unseen classes only."""
    u_idx = torch.tensor(list(unseen_classes), device=scores.device, dtype=torch.long)
    u_scores = scores[:, u_idx]
    local_preds = u_scores.argmax(dim=1)
    preds = u_idx[local_preds].detach().cpu().numpy()
    labels_np = labels.detach().cpu().numpy()
    accs = []
    for c in unseen_classes:
        mask = labels_np == int(c)
        if mask.any():
            accs.append(float((preds[mask] == int(c)).mean()))
    return float(np.mean(accs)) * 100.0 if accs else 0.0


def exact_ausuc_from_logits(logits: torch.Tensor, labels: torch.Tensor, seen_classes, unseen_classes, active_classes=None, n_curve_points: int = 101):
    """Exact analytical AUSUC for single-logit calibrated stacking: q_y - gamma * I[y in seen].

    Also returns a clean resampled S-U curve (n_curve_points) for plotting!
    """
    logits = mask_inactive_classes(logits.float(), active_classes).detach().cpu().numpy()
    labels_np = labels.detach().cpu().numpy()
    seen_list = [int(c) for c in seen_classes]
    unseen_list = [int(c) for c in unseen_classes]
    seen_arr = np.array(seen_list, dtype=np.int64)
    unseen_arr = np.array(unseen_list, dtype=np.int64)

    seen_scores = logits[:, seen_arr]
    unseen_scores = logits[:, unseen_arr]
    best_seen_val = seen_scores.max(axis=1)
    best_seen_cls = seen_arr[seen_scores.argmax(axis=1)]
    best_unseen_val = unseen_scores.max(axis=1)
    best_unseen_cls = unseen_arr[unseen_scores.argmax(axis=1)]

    # Sample i switches from seen->unseen at gamma = delta_i = best_seen_val - best_unseen_val
    deltas = best_seen_val - best_unseen_val

    # Weight of each sample in macro-S and macro-U
    seen_counts = {c: int((labels_np == c).sum()) for c in seen_list}
    unseen_counts = {c: int((labels_np == c).sum()) for c in unseen_list}
    n_seen_active = sum(1 for c in seen_list if seen_counts[c] > 0)
    n_unseen_active = sum(1 for c in unseen_list if unseen_counts[c] > 0)

    seen_w = np.zeros(len(labels_np), dtype=np.float64)
    unseen_w = np.zeros(len(labels_np), dtype=np.float64)
    for i, y in enumerate(labels_np):
        if y in seen_counts and seen_counts[y] > 0 and best_seen_cls[i] == y:
            seen_w[i] = 1.0 / (n_seen_active * seen_counts[y])
        if y in unseen_counts and unseen_counts[y] > 0 and best_unseen_cls[i] == y:
            unseen_w[i] = 1.0 / (n_unseen_active * unseen_counts[y])

    # Sweep gamma from -inf (all predicted seen) to +inf (all predicted unseen)
    order = np.argsort(deltas)
    # Handle ties in deltas cleanly
    sorted_deltas = deltas[order]
    s_cur = float(seen_w.sum())
    u_cur = 0.0
    s_pts = [s_cur]
    u_pts = [u_cur]

    i = 0
    n = len(order)
    while i < n:
        j = i + 1
        while j < n and sorted_deltas[j] == sorted_deltas[i]:
            j += 1
        idx_block = order[i:j]
        s_cur -= float(seen_w[idx_block].sum())
        u_cur += float(unseen_w[idx_block].sum())
        s_pts.append(max(0.0, s_cur))
        u_pts.append(min(1.0, u_cur))
        i = j

    s_pts = np.array(s_pts, dtype=np.float64)
    u_pts = np.array(u_pts, dtype=np.float64)
    # Integrate U(S) dS (since S decreases from S_max to 0, reverse for positive area)
    ausuc = float(np.trapezoid(u_pts[::-1], s_pts[::-1])) * 100.0 if hasattr(np, "trapezoid") else float(np.trapz(u_pts[::-1], s_pts[::-1])) * 100.0

    # Resample curve on uniform index grid for clean plotting
    pick = np.linspace(0, len(s_pts) - 1, n_curve_points).astype(int)
    curve = list(zip((s_pts[pick] * 100.0).tolist(), (u_pts[pick] * 100.0).tolist()))
    return ausuc, curve


def fused_probs_from_logits(
    cls_logits: torch.Tensor,
    proto_cos: torch.Tensor,
    seen_classes,
    gamma_cls: float,
    gamma_proto: float,
    eta: float,
    temperature: float = 0.07,
    active_classes=None,
    cls_seen_only_mode: bool = False,
):
    """Compute fused class probabilities matching PCF-SPCGAN (supports shared or separate gammas).

    If cls_seen_only_mode=True (Generator-Free Seen-Only Softmax Control), cls_logits has
    softmax computed ONLY over seen_classes (zero probability mass on unseen_classes),
    while proto_probs is calibrated over active_classes!
    """
    device = cls_logits.device
    seen_idx = torch.tensor(list(seen_classes), device=device, dtype=torch.long)

    # Prototype branch
    proto_logits = proto_cos / temperature
    if gamma_proto != 0.0:
        proto_logits = proto_logits.clone()
        proto_logits[:, seen_idx] -= gamma_proto
    proto_logits = mask_inactive_classes(proto_logits, active_classes)
    proto_probs = F.softmax(proto_logits, dim=1)

    if eta >= 1.0:
        return proto_probs

    # Classifier branch
    if cls_seen_only_mode:
        # Softmax restricted strictly to seen classes; unseen classes receive 0 mass
        c_seen = cls_logits[:, seen_idx]
        p_seen = F.softmax(c_seen, dim=1)
        cls_probs = torch.zeros_like(proto_probs)
        cls_probs[:, seen_idx] = p_seen
    else:
        c_logits = cls_logits.clone()
        if gamma_cls != 0.0:
            c_logits[:, seen_idx] -= gamma_cls
        c_logits = mask_inactive_classes(c_logits, active_classes)
        cls_probs = F.softmax(c_logits, dim=1)

    if eta <= 0.0:
        return cls_probs

    return (1.0 - eta) * cls_probs + eta * proto_probs


def sweep_ausuc_fused(
    cls_logits: torch.Tensor,
    proto_cos: torch.Tensor,
    labels: torch.Tensor,
    seen_classes,
    unseen_classes,
    eta: float,
    temperature: float = 0.07,
    active_classes=None,
    cls_seen_only_mode: bool = False,
    gamma_grid=None,
):
    """Compute AUSUC and S-U curve for probability-fused methods by sweeping gamma."""
    if gamma_grid is None:
        # Dense sweep covering full transition from S_max/U=0 to S=0/U_max
        gamma_grid = np.concatenate([
            np.linspace(-15.0, -3.0, 25),
            np.linspace(-2.8, 6.0, 111),
            np.linspace(6.5, 25.0, 38),
        ])
    s_list = []
    u_list = []
    for g in gamma_grid:
        probs = fused_probs_from_logits(
            cls_logits, proto_cos, seen_classes,
            gamma_cls=float(g), gamma_proto=float(g),
            eta=eta, temperature=temperature,
            active_classes=active_classes,
            cls_seen_only_mode=cls_seen_only_mode,
        )
        preds = probs.argmax(dim=1)
        s, u, _ = macro_seen_unseen_accuracy(preds, labels, seen_classes, unseen_classes)
        s_list.append(s / 100.0)
        u_list.append(u / 100.0)

    # Ensure exact boundary endpoints (S_max, 0) and (0, U_max) are included
    s_max = max(s_list)
    u_max = max(u_list)
    pts = [(s_max, 0.0)] + list(zip(s_list, u_list)) + [(0.0, u_max)]
    # Sort by S ascending, breaking ties by U descending to form upper envelope
    pts.sort(key=lambda x: (x[0], -x[1]))
    s_arr = np.array([p[0] for p in pts], dtype=np.float64)
    u_arr = np.array([p[1] for p in pts], dtype=np.float64)
    # Deduplicate identical S values by taking max U at each S
    uniq_s, inv = np.unique(s_arr, return_inverse=True)
    uniq_u = np.zeros_like(uniq_s)
    for k in range(len(uniq_s)):
        uniq_u[k] = u_arr[inv == k].max()

    ausuc = float(np.trapezoid(uniq_u, uniq_s)) * 100.0 if hasattr(np, "trapezoid") else float(np.trapz(uniq_u, uniq_s)) * 100.0
    # Return curve ordered from high S to low S
    curve = list(zip((uniq_s[::-1] * 100.0).tolist(), (uniq_u[::-1] * 100.0).tolist()))
    return ausuc, curve


# ---------------------------------------------------------------------------
# 3. Structural Loss Variants (for Exp 2 — R1-2 & R2 Major #11)
# ---------------------------------------------------------------------------

def calc_structural_loss_variant(semantics: torch.Tensor, fake_feats: torch.Tensor, labels: torch.Tensor, variant: str = "orig"):
    """Compute structural preservation loss under multiple formulations.

    Variants:
      - 'none': 0
      - 'orig': Original Eq. (5) full-matrix MSE (includes same-class pairs where cos(a_i, a_j)=1)
      - 'cross': Off-diagonal cross-class MSE only (masks out y_i == y_j to avoid intra-class collapse)
      - 'centered': Centered / z-scored cross-class Pearson correlation loss (1 - corr) —
                    removes both same-class collapse AND the CLIP text-image modality gap!
      - 'rank': Smooth pairwise ranking loss on cross-class similarity orderings!
    """
    if variant == "none":
        return torch.zeros((), device=fake_feats.device)

    a = F.normalize(semantics, p=2, dim=1)
    x = F.normalize(fake_feats, p=2, dim=1)
    s_sem = a @ a.T
    s_vis = x @ x.T

    if variant == "orig":
        return F.mse_loss(s_sem, s_vis)

    # Mask strictly to cross-class pairs (y_i != y_j)
    cross_mask = labels.view(-1, 1) != labels.view(1, -1)
    if not cross_mask.any():
        return torch.zeros((), device=fake_feats.device)

    v_sem = s_sem[cross_mask]
    v_vis = s_vis[cross_mask]

    if variant == "cross":
        return F.mse_loss(v_sem, v_vis)

    if variant == "centered":
        # Z-score both cross-class similarity distributions -> invariant to modality-gap shift & scale!
        z_sem = (v_sem - v_sem.mean()) / (v_sem.std().clamp_min(1e-6))
        z_vis = (v_vis - v_vis.mean()) / (v_vis.std().clamp_min(1e-6))
        corr = (z_sem * z_vis).mean().clamp(-1.0, 1.0)
        return 1.0 - corr

    if variant == "rank":
        # Sample pairwise order comparisons among cross-class similarities (differentiable rank surrogate)
        n_pairs = min(2048, v_sem.numel())
        idx1 = torch.randint(0, v_sem.numel(), (n_pairs,), device=fake_feats.device)
        idx2 = torch.randint(0, v_sem.numel(), (n_pairs,), device=fake_feats.device)
        diff_sem = v_sem[idx1] - v_sem[idx2]
        diff_vis = v_vis[idx1] - v_vis[idx2]
        # Keep pairs with clear semantic rank separation
        valid = diff_sem.abs() > 0.02
        if not valid.any():
            return torch.zeros((), device=fake_feats.device)
        sign_sem = torch.sign(diff_sem[valid])
        return F.softplus(-10.0 * sign_sem * diff_vis[valid]).mean()

    raise ValueError(f"Unknown structural loss variant: {variant}")


def train_classifier_fast(features, labels, num_classes, epochs=50, batch_size=64, lr=1e-3, device="cuda"):
    """Mathematically identical GPU-resident mini-batch linear classifier (10x faster than CPU DataLoader)."""
    feats = features.to(device)
    labs = labels.to(device)
    n = feats.size(0)
    clf = SimpleClassifier(feats.size(1), num_classes).to(device)
    criterion = nn.CrossEntropyLoss()
    opt = optim.Adam(clf.parameters(), lr=lr)
    clf.train()
    for _ in range(epochs):
        perm = torch.randperm(n, device=device)
        for start in range(0, n, batch_size):
            idx = perm[start : start + batch_size]
            opt.zero_grad()
            loss = criterion(clf(feats[idx]), labs[idx])
            loss.backward()
            opt.step()
    return clf


def train_spcgan_flexible(
    train_features: torch.Tensor,
    train_labels: torch.Tensor,
    attributes: torch.Tensor,
    seen_classes,
    unseen_classes,
    noise_dim: int = 15,
    hidden_dim: int = 1024,
    batch_size: int = 128,
    epochs: int = 100,
    lr: float = 1e-4,
    lambda_gp: float = 10.0,
    critic_steps: int = 5,
    alpha: float = 1.0,
    beta: float = 0.1,
    tau_con: float = 0.1,
    lsp_variant: str = "orig",
    use_lcon: bool = True,
    fake_seen_per_class: int = 50,
    fake_unseen_per_class: int = 1000,
    classifier_epochs: int = 50,
    classifier_lr: float = 1e-3,
    device: str = "cuda",
):
    """Train SPCGAN (with flexible structural-loss variant) and return (netG, classifier, fake_seen, fake_unseen)."""
    semantic_dim = attributes.size(1)
    visual_dim = train_features.size(1)
    n = train_features.size(0)
    eff_bs = min(batch_size, n)
    n_batches = n // eff_bs if n >= eff_bs else 1

    feats_gpu = train_features.float().to(device)
    labels_gpu = train_labels.long().to(device)
    attrs_gpu = attributes.float().to(device)

    netG = Generator(semantic_dim, noise_dim, visual_dim, hidden_dim=hidden_dim).to(device)
    netD = Discriminator(semantic_dim, visual_dim, hidden_dim=hidden_dim).to(device)
    optG = optim.Adam(netG.parameters(), lr=lr, betas=(0.5, 0.999))
    optD = optim.Adam(netD.parameters(), lr=lr, betas=(0.5, 0.999))

    for _ in range(epochs):
        perm = torch.randperm(n, device=device)
        for b in range(n_batches):
            idx = perm[b * eff_bs : (b + 1) * eff_bs]
            real_feats = feats_gpu[idx]
            labels = labels_gpu[idx]
            semantics = attrs_gpu[labels]
            bs = real_feats.size(0)

            for _ in range(critic_steps):
                optD.zero_grad()
                z = torch.randn(bs, noise_dim, device=device)
                fake_feats = netG(z, semantics)
                d_real = netD(real_feats, semantics).mean()
                d_fake = netD(fake_feats.detach(), semantics).mean()
                gp = calc_gradient_penalty(netD, real_feats, fake_feats.detach(), semantics, lambda_gp, device)
                d_loss = d_fake - d_real + gp
                d_loss.backward()
                optD.step()

            optG.zero_grad()
            z = torch.randn(bs, noise_dim, device=device)
            fake_feats = netG(z, semantics)
            g_wgan = -netD(fake_feats, semantics).mean()
            loss_sp = calc_structural_loss_variant(semantics, fake_feats, labels, variant=lsp_variant) if alpha > 0 and lsp_variant != "none" else torch.zeros((), device=device)
            loss_con = calc_contrastive_loss(fake_feats, real_feats, labels, temperature=tau_con) if (use_lcon and beta > 0) else torch.zeros((), device=device)
            g_loss = g_wgan + alpha * loss_sp + beta * loss_con
            g_loss.backward()
            optG.step()

    fake_seen_feats, fake_seen_labels = generate_synthetic_data(
        netG, seen_classes, attributes, fake_seen_per_class, noise_dim, device
    )
    fake_unseen_feats, fake_unseen_labels = generate_synthetic_data(
        netG, unseen_classes, attributes, fake_unseen_per_class, noise_dim, device
    )

    all_feats = torch.cat([feats_gpu, fake_seen_feats, fake_unseen_feats], dim=0)
    all_labels = torch.cat([labels_gpu, fake_seen_labels, fake_unseen_labels], dim=0)
    classifier = train_classifier_fast(
        all_feats, all_labels, attributes.size(0),
        epochs=classifier_epochs, lr=classifier_lr, device=device,
    )
    return netG, classifier, (fake_seen_feats.cpu(), fake_seen_labels.cpu()), (fake_unseen_feats.cpu(), fake_unseen_labels.cpu())


# ---------------------------------------------------------------------------
# 4. Baseline Model Builders (returning raw logits for uniform calibration & AUSUC!)
# ---------------------------------------------------------------------------

def get_clip_cos_logits(test_features: torch.Tensor, attributes: torch.Tensor, device: str = "cuda"):
    x = F.normalize(test_features.float(), p=2, dim=1).to(device)
    a = F.normalize(attributes.float(), p=2, dim=1).to(device)
    return x @ a.T


def get_eszsl_logits(pack: dict, reg: float = 1e-3, sem_reg: float = 1e-3, device: str = "cuda"):
    train_x = F.normalize(pack["train_features"].float(), p=2, dim=1).to(device)
    test_x = F.normalize(pack["test_features"].float(), p=2, dim=1).to(device)
    attrs = F.normalize(pack["attributes"].float(), p=2, dim=1).to(device)
    train_y = pack["train_labels"].long().to(device)
    seen = [int(c) for c in pack["seen_classes"]]
    c2l = {c: i for i, c in enumerate(seen)}
    local_y = torch.tensor([c2l[int(y)] for y in train_y.tolist()], device=device)
    one_hot = F.one_hot(local_y, num_classes=len(seen)).float()
    seen_a = attrs[seen]
    xtx = train_x.T @ train_x
    sts = seen_a.T @ seen_a
    eye_x = torch.eye(xtx.size(0), device=device, dtype=train_x.dtype)
    eye_s = torch.eye(sts.size(0), device=device, dtype=train_x.dtype)
    left = torch.linalg.solve(xtx + reg * eye_x, train_x.T @ one_hot @ seen_a)
    compat = torch.linalg.solve(sts + sem_reg * eye_s, left.T).T
    return test_x @ compat @ attrs.T


def get_sae_logits(pack: dict, reg: float = 1e-3, device: str = "cuda"):
    train_x = F.normalize(pack["train_features"].float(), p=2, dim=1).to(device)
    test_x = F.normalize(pack["test_features"].float(), p=2, dim=1).to(device)
    attrs = F.normalize(pack["attributes"].float(), p=2, dim=1).to(device)
    train_y = pack["train_labels"].long().to(device)
    targets = attrs[train_y]
    xtx = train_x.T @ train_x
    eye = torch.eye(xtx.size(0), device=device, dtype=train_x.dtype)
    proj = torch.linalg.solve(xtx + reg * eye, train_x.T @ targets)
    proj_test = F.normalize(test_x @ proj, p=2, dim=1)
    return proj_test @ attrs.T


def train_cada_vae_classifier(
    pack: dict,
    epochs: int = 100,
    batch_size: int = 128,
    lr: float = 1e-4,
    hidden_dim: int = 1024,
    latent_dim: int = 128,
    fake_seen_per_class: int = 50,
    fake_unseen_per_class: int = 1000,
    classifier_epochs: int = 50,
    device: str = "cuda",
):
    from src.baselines import AlignedVAE, _kl_divergence, generate_cada_vae_features
    feats_gpu = pack["train_features"].float().to(device)
    labels_gpu = pack["train_labels"].long().to(device)
    attrs_gpu = pack["attributes"].float().to(device)
    n = feats_gpu.size(0)
    eff_bs = min(batch_size, n)
    n_batches = n // eff_bs if n >= eff_bs else 1
    vdim = feats_gpu.size(1)
    sdim = attrs_gpu.size(1)
    model = AlignedVAE(vdim, sdim, hidden_dim=hidden_dim, latent_dim=latent_dim).to(device)
    opt = optim.Adam(model.parameters(), lr=lr)
    for _ in range(epochs):
        perm = torch.randperm(n, device=device)
        for b in range(n_batches):
            idx = perm[b * eff_bs : (b + 1) * eff_bs]
            real_x = feats_gpu[idx]
            sem = attrs_gpu[labels_gpu[idx]]
            vx_mu, vx_lv = model.visual_encoder(real_x)
            se_mu, se_lv = model.semantic_encoder(sem)
            zv = model.reparameterize(vx_mu, vx_lv)
            zs = model.reparameterize(se_mu, se_lv)
            loss = (
                F.mse_loss(model.visual_decoder(zv), real_x)
                + F.mse_loss(model.semantic_decoder(zs), sem)
                + 0.25 * (F.mse_loss(model.visual_decoder(zs), real_x) + F.mse_loss(model.semantic_decoder(zv), sem))
                + 1.0 * (F.mse_loss(vx_mu, se_mu) + F.mse_loss(vx_lv, se_lv))
                + 0.01 * (_kl_divergence(vx_mu, vx_lv) + _kl_divergence(se_mu, se_lv))
            )
            opt.zero_grad()
            loss.backward()
            opt.step()
    fs_x, fs_y = generate_cada_vae_features(model, pack["seen_classes"], pack["attributes"], fake_seen_per_class, device)
    fu_x, fu_y = generate_cada_vae_features(model, pack["unseen_classes"], pack["attributes"], fake_unseen_per_class, device)
    all_x = torch.cat([feats_gpu, fs_x, fu_x], dim=0)
    all_y = torch.cat([labels_gpu, fs_y, fu_y], dim=0)
    return train_classifier_fast(all_x, all_y, pack["attributes"].size(0), epochs=classifier_epochs, device=device)


def train_tf_vaegan_classifier(
    pack: dict,
    epochs: int = 100,
    batch_size: int = 128,
    lr: float = 1e-4,
    hidden_dim: int = 1024,
    latent_dim: int = 128,
    critic_steps: int = 5,
    fake_seen_per_class: int = 50,
    fake_unseen_per_class: int = 1000,
    classifier_epochs: int = 50,
    aux_classifier_epochs: int = 25,
    device: str = "cuda",
):
    from src.baselines import ConditionalDecoder, Encoder, _kl_divergence, generate_tf_vaegan_features
    feats_gpu = pack["train_features"].float().to(device)
    labels_gpu = pack["train_labels"].long().to(device)
    attrs_gpu = pack["attributes"].float().to(device)
    n = feats_gpu.size(0)
    eff_bs = min(batch_size, n)
    n_batches = n // eff_bs if n >= eff_bs else 1
    vdim = feats_gpu.size(1)
    sdim = attrs_gpu.size(1)
    enc = Encoder(vdim + sdim, hidden_dim, latent_dim).to(device)
    dec = ConditionalDecoder(latent_dim, sdim, hidden_dim, vdim).to(device)
    disc = Discriminator(sdim, vdim, hidden_dim=hidden_dim).to(device)
    opt_eg = optim.Adam(list(enc.parameters()) + list(dec.parameters()), lr=lr, betas=(0.5, 0.999))
    opt_d = optim.Adam(disc.parameters(), lr=lr, betas=(0.5, 0.999))
    aux_cls = train_classifier_fast(
        feats_gpu, labels_gpu,
        pack["attributes"].size(0), epochs=aux_classifier_epochs, device=device,
    )
    aux_cls.eval()
    for p in aux_cls.parameters():
        p.requires_grad_(False)
    for _ in range(epochs):
        perm = torch.randperm(n, device=device)
        for b in range(n_batches):
            idx = perm[b * eff_bs : (b + 1) * eff_bs]
            real_x = feats_gpu[idx]
            y = labels_gpu[idx]
            sem = attrs_gpu[y]
            bs = real_x.size(0)
            for _ in range(critic_steps):
                opt_d.zero_grad()
                z = torch.randn(bs, latent_dim, device=device)
                with torch.no_grad():
                    fake_x = dec(z, sem)
                gp = calc_gradient_penalty(disc, real_x, fake_x, sem, 10.0, device)
                d_loss = disc(fake_x, sem).mean() - disc(real_x, sem).mean() + gp
                d_loss.backward()
                opt_d.step()
            opt_eg.zero_grad()
            mu, lv = enc(torch.cat([real_x, sem], dim=1))
            z_enc = mu + torch.randn_like(mu) * torch.exp(0.5 * lv)
            rec_x = dec(z_enc, sem)
            fake_x = dec(torch.randn(bs, latent_dim, device=device), sem)
            eg_loss = (
                10.0 * F.mse_loss(rec_x, real_x)
                + 0.01 * _kl_divergence(mu, lv)
                + 1.0 * (-0.5 * (disc(rec_x, sem).mean() + disc(fake_x, sem).mean()))
                + 0.1 * 0.5 * (F.cross_entropy(aux_cls(rec_x), y) + F.cross_entropy(aux_cls(fake_x), y))
            )
            eg_loss.backward()
            opt_eg.step()
    fs_x, fs_y = generate_tf_vaegan_features(dec, pack["seen_classes"], pack["attributes"], latent_dim, fake_seen_per_class, device)
    fu_x, fu_y = generate_tf_vaegan_features(dec, pack["unseen_classes"], pack["attributes"], latent_dim, fake_unseen_per_class, device)
    all_x = torch.cat([feats_gpu, fs_x, fu_x], dim=0)
    all_y = torch.cat([labels_gpu, fs_y, fu_y], dim=0)
    return train_classifier_fast(all_x, all_y, pack["attributes"].size(0), epochs=classifier_epochs, device=device)


def eval_single_logit_with_gamma(logits: torch.Tensor, labels: torch.Tensor, seen_classes, unseen_classes, gamma: float, active_classes=None):
    c = logits.clone()
    if gamma != 0.0:
        seen_idx = torch.tensor(list(seen_classes), device=c.device, dtype=torch.long)
        c[:, seen_idx] -= gamma
    c = mask_inactive_classes(c, active_classes)
    preds = c.argmax(dim=1)
    return macro_seen_unseen_accuracy(preds, labels, seen_classes, unseen_classes)


def select_best_gamma_single(proxy_logits_list, proxy_packs, gamma_grid):
    """Select scalar gamma maximizing mean proxy H across proxy splits/seeds."""
    best_g = gamma_grid[0]
    best_h = -1.0
    surface = []
    for g in gamma_grid:
        hs, ss, us = [], [], []
        for logits, ppack in zip(proxy_logits_list, proxy_packs):
            s, u, h = eval_single_logit_with_gamma(
                logits, ppack["test_labels"], ppack["seen_classes"], ppack["unseen_classes"],
                float(g), active_classes=ppack["active_classes"],
            )
            ss.append(s); us.append(u); hs.append(h)
        mh = float(np.mean(hs))
        surface.append({"gamma": float(g), "S_mean": float(np.mean(ss)), "U_mean": float(np.mean(us)), "H_mean": mh})
        if mh > best_h:
            best_h = mh
            best_g = float(g)
    return best_g, best_h, surface


def select_best_gamma_eta_fused(
    proxy_cls_logits_list,
    proxy_proto_cos_list,
    proxy_packs,
    gamma_grid,
    eta_grid,
    temperature: float = 0.07,
    cls_seen_only_mode: bool = False,
):
    """Select (gamma, eta) maximizing mean proxy H across proxy splits/seeds."""
    best_pair = (float(gamma_grid[0]), float(eta_grid[0]))
    best_h = -1.0
    surface = []
    for g in gamma_grid:
        for e in eta_grid:
            hs, ss, us = [], [], []
            for cls_l, p_cos, ppack in zip(proxy_cls_logits_list, proxy_proto_cos_list, proxy_packs):
                probs = fused_probs_from_logits(
                    cls_l, p_cos, ppack["seen_classes"],
                    gamma_cls=float(g), gamma_proto=float(g),
                    eta=float(e), temperature=temperature,
                    active_classes=ppack["active_classes"],
                    cls_seen_only_mode=cls_seen_only_mode,
                )
                preds = probs.argmax(dim=1)
                s, u, h = macro_seen_unseen_accuracy(preds, ppack["test_labels"], ppack["seen_classes"], ppack["unseen_classes"])
                ss.append(s); us.append(u); hs.append(h)
            mh = float(np.mean(hs))
            surface.append({
                "gamma": float(g), "eta": float(e),
                "S_mean": float(np.mean(ss)), "U_mean": float(np.mean(us)),
                "H_mean": mh, "H_std": float(np.std(hs, ddof=1)) if len(hs) > 1 else 0.0,
            })
            if mh > best_h:
                best_h = mh
                best_pair = (float(g), float(e))
    return best_pair[0], best_pair[1], best_h, surface
