"""Heterogeneous K-job TF32 Super-Batched Trainer for A100-SXM4-40GB.

Allows stacking K = 30..45 completely independent training jobs (spanning different
splits, proxy splits, loss variants, hyperparameters, and random seeds) into a
SINGLE GPU torch.bmm pass at ~6.5s per 100-epoch AID model / ~19s per NWPU model!

Every slice k has strictly independent:
  - Training feature matrix & label vector (zero data cross-talk)
  - Semantic attribute matrix (supports multi-prompt batching!)
  - Kaiming-uniform weight initialization seeded by job['seed']
  - Per-epoch random mini-batch sampling & Gaussian noise draws
  - Per-slice loss weights (alpha_k, beta_k, tau_k) and structural loss variant
  - Element-wise fused Adam optimizer states
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim

from batched_rev import (
    BatchedDecoder,
    BatchedDiscriminator,
    BatchedEncoder,
    BatchedGenerator,
    BatchedLinear,
    _batched_lcon,
    _batched_lsp,
    eval_batched_classifier_logits,
    train_linear_classifiers_batched,
)


def enable_a100_tf32():
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.set_float32_matmul_precision("high")


def _mixed_lsp(sem, fake, labs, variants_list):
    """Compute per-slice structural loss supporting mixed variants inside one super-batch."""
    K = fake.size(0)
    out = torch.zeros(K, device=fake.device)
    by_var = {}
    for k, v in enumerate(variants_list):
        if v != "none":
            by_var.setdefault(v, []).append(k)
    for v, idxs in by_var.items():
        idx_t = torch.tensor(idxs, device=fake.device, dtype=torch.long)
        out[idx_t] = _batched_lsp(sem[idx_t], fake[idx_t], labs[idx_t], v)
    return out


def _mixed_lcon(fake, real, labs, taus_list, betas_list):
    """Compute per-slice InfoNCE loss supporting mixed tau values inside one super-batch."""
    K = fake.size(0)
    out = torch.zeros(K, device=fake.device)
    by_tau = {}
    for k, (tau, beta) in enumerate(zip(taus_list, betas_list)):
        if beta > 0:
            by_tau.setdefault(float(tau), []).append(k)
    for tau, idxs in by_tau.items():
        idx_t = torch.tensor(idxs, device=fake.device, dtype=torch.long)
        out[idx_t] = _batched_lcon(fake[idx_t], real[idx_t], labs[idx_t], tau=tau)
    return out


def _train_linear_single_fast(feats, labs, num_classes, seed, epochs=50, batch_size=64, lr=1e-3, device="cuda"):
    """Fast GPU linear classifier when job sample counts N_k differ across splits."""
    clf = BatchedLinear(1, feats.size(1), num_classes, seeds=[seed * 307 + 7]).to(device)
    opt = optim.Adam(clf.parameters(), lr=lr, fused=(device == "cuda"))
    n = feats.size(0)
    for _ in range(epochs):
        perm = torch.randperm(n, device=device)
        for st in range(0, n, batch_size):
            idx = perm[st : st + batch_size]
            opt.zero_grad(set_to_none=True)
            logits = clf(feats[idx].unsqueeze(0)).squeeze(0)
            loss = F.cross_entropy(logits, labs[idx])
            loss.backward()
            opt.step()
    clf.eval()
    return clf


def run_spcgan_superbatch(
    jobs: list,
    epochs: int = 100,
    batch_size: int = 128,
    noise_dim: int = 15,
    hidden_dim: int = 1024,
    lr: float = 1e-4,
    lambda_gp: float = 10.0,
    critic_steps: int = 5,
    classifier_epochs: int = 50,
    classifier_lr: float = 1e-3,
    device: str = "cuda",
    chunk_size: int = 36,
):
    """Execute an arbitrary list of SPCGAN/f-CLSWGAN jobs in TF32 super-batches of size chunk_size.

    Each job dict must contain:
      - train_features: Tensor (N_k, D)
      - train_labels: Tensor (N_k,)
      - attributes: Tensor (C, D)
      - seen_classes: list[int]
      - unseen_classes: list[int]
      - test_features: Tensor (M_k, D)
      - seed: int
      Optional:
      - alpha (default 1.0), beta (default 0.1), tau_con (default 0.1)
      - lsp_variant (default 'orig')
      - fake_seen_per_class (default 50), fake_unseen_per_class (default 1000)
      - return_synthetic (default False)
      - return_generator (default False)

    Returns a list of result dicts (same order as jobs):
      - test_logits: Tensor (M_k, C) on CPU
      - cls_weight: Tensor (D, C) on CPU
      - fake_seen / fake_unseen (if return_synthetic)
    """
    enable_a100_tf32()
    results = [None] * len(jobs)

    for chunk_start in range(0, len(jobs), chunk_size):
        chunk = jobs[chunk_start : chunk_start + chunk_size]
        K = len(chunk)
        seeds = [int(j["seed"]) for j in chunk]
        sdim = chunk[0]["attributes"].size(1)
        vdim = chunk[0]["train_features"].size(1)
        num_classes = chunk[0]["attributes"].size(0)

        # Pad per-job training tensors to max_N along sample dim (using modular wrap for sampling!)
        n_list = [j["train_features"].size(0) for j in chunk]
        max_n = max(n_list)
        eff_bs = min(batch_size, min(n_list))
        n_batches = max(1, int(round(sum(n_list) / len(n_list))) // eff_bs)

        feats_pad = torch.zeros(K, max_n, vdim, device=device, dtype=torch.float32)
        labs_pad = torch.zeros(K, max_n, device=device, dtype=torch.long)
        attrs_k = torch.zeros(K, num_classes, sdim, device=device, dtype=torch.float32)
        n_tensor = torch.tensor(n_list, device=device, dtype=torch.long).unsqueeze(1)  # (K, 1)

        for k, j in enumerate(chunk):
            nk = n_list[k]
            feats_pad[k, :nk] = j["train_features"].float().to(device)
            labs_pad[k, :nk] = j["train_labels"].long().to(device)
            attrs_k[k] = j["attributes"].float().to(device)

        alphas = torch.tensor([float(j.get("alpha", 1.0)) for j in chunk], device=device)
        betas = torch.tensor([float(j.get("beta", 0.1)) for j in chunk], device=device)
        taus = [float(j.get("tau_con", 0.1)) for j in chunk]
        lsp_vars = [str(j.get("lsp_variant", "orig")) for j in chunk]
        betas_list = [float(j.get("beta", 0.1)) for j in chunk]

        torch.manual_seed(seeds[0] + 10007 * K + chunk_start)
        if device == "cuda":
            torch.cuda.manual_seed_all(seeds[0] + 10007 * K + chunk_start)

        netG = BatchedGenerator(K, sdim, noise_dim, vdim, hidden_dim=hidden_dim, seeds=seeds).to(device)
        netD = BatchedDiscriminator(K, sdim, vdim, hidden_dim=hidden_dim, seeds=seeds).to(device)
        optG = optim.Adam(netG.parameters(), lr=lr, betas=(0.5, 0.999), fused=(device == "cuda"))
        optD = optim.Adam(netD.parameters(), lr=lr, betas=(0.5, 0.999), fused=(device == "cuda"))

        k_idx = torch.arange(K, device=device).unsqueeze(1)  # (K, 1)

        for _ in range(epochs):
            # Per-job independent random permutation over [0, n_k)
            # Generate uniform random scores; mask >= n_k to 2.0 so indices < n_k come first!
            scores = torch.rand(K, max_n, device=device)
            pos = torch.arange(max_n, device=device).unsqueeze(0)
            scores = scores.masked_fill(pos >= n_tensor, 2.0)
            perms = torch.argsort(scores, dim=1)  # (K, max_n), first n_k entries are perm of [0, n_k)

            for b in range(n_batches):
                # Modular wrap only if n_batches * eff_bs > n_k for the smallest split in the chunk
                raw_col = torch.arange(b * eff_bs, (b + 1) * eff_bs, device=device).unsqueeze(0)  # (1, B)
                col = raw_col % n_tensor  # (K, B) strictly inside [0, n_k)
                idx = perms[k_idx, col]   # (K, B)
                real_x = feats_pad[k_idx, idx]           # (K, B, D)
                labs = labs_pad[k_idx, idx]              # (K, B)
                sem = attrs_k[k_idx, labs]               # (K, B, S)

                for _ in range(critic_steps):
                    optD.zero_grad(set_to_none=True)
                    with torch.no_grad():
                        z = torch.randn(K, eff_bs, noise_dim, device=device)
                        fake_x = netG(z, sem)
                    alp = torch.rand(K, eff_bs, 1, device=device)
                    interp = (alp * real_x + (1.0 - alp) * fake_x).requires_grad_(True)
                    d_i = netD(interp, sem)
                    grads = torch.autograd.grad(
                        d_i.sum(), interp, create_graph=True, retain_graph=True, only_inputs=True
                    )[0]
                    gp = ((grads.norm(2, dim=2) - 1.0) ** 2).mean(dim=1) * lambda_gp
                    d_loss = netD(fake_x, sem).mean(dim=(1, 2)) - netD(real_x, sem).mean(dim=(1, 2)) + gp
                    d_loss.sum().backward()
                    optD.step()

                optG.zero_grad(set_to_none=True)
                z = torch.randn(K, eff_bs, noise_dim, device=device)
                fake_x = netG(z, sem)
                g_wgan = -netD(fake_x, sem).mean(dim=(1, 2))
                loss_sp = _mixed_lsp(sem, fake_x, labs, lsp_vars)
                loss_con = _mixed_lcon(fake_x, real_x, labs, taus, betas_list)
                g_loss = g_wgan + alphas * loss_sp + betas * loss_con
                g_loss.sum().backward()
                optG.step()

        # Generate synthetic features & fit linear classifiers!
        netG.eval()
        # Check if all jobs in chunk have identical total classifier sample count -> batched classifier!
        all_syn_x = []
        all_syn_y = []
        fs_store = [None] * K
        fu_store = [None] * K

        with torch.no_grad():
            for k, j in enumerate(chunk):
                ns = int(j.get("fake_seen_per_class", 50))
                nu = int(j.get("fake_unseen_per_class", 1000))
                ak = attrs_k[k]  # (C, S)
                w1, b1 = netG.fc1.weight[k], netG.fc1.bias[k]
                w2, b2 = netG.fc2.weight[k], netG.fc2.bias[k]
                w3, b3 = netG.fc3.weight[k], netG.fc3.bias[k]

                def gen_one(cls_list, n_per):
                    if n_per <= 0 or len(cls_list) == 0:
                        return torch.empty(0, vdim, device=device), torch.empty(0, dtype=torch.long, device=device)
                    cids = torch.tensor(list(cls_list), device=device, dtype=torch.long).repeat_interleave(n_per)
                    sa = ak[cids]
                    zz = torch.randn(cids.size(0), noise_dim, device=device)
                    h = torch.cat([zz, sa], dim=1)
                    h = F.leaky_relu(h @ w1 + b1, 0.2, inplace=True)
                    h = F.leaky_relu(h @ w2 + b2, 0.2, inplace=True)
                    fx = F.normalize(h @ w3 + b3, p=2, dim=1)
                    return fx, cids

                fs_x, fs_y = gen_one(j["seen_classes"], ns)
                fu_x, fu_y = gen_one(j["unseen_classes"], nu)
                if j.get("return_synthetic", False):
                    fs_store[k] = (fs_x.cpu(), fs_y.cpu())
                    fu_store[k] = (fu_x.cpu(), fu_y.cpu())

                rx = feats_pad[k, : n_list[k]]
                ry = labs_pad[k, : n_list[k]]
                all_syn_x.append(torch.cat([rx, fs_x, fu_x], dim=0))
                all_syn_y.append(torch.cat([ry, fs_y, fu_y], dim=0))

        # Group by total classifier sample count for super-fast batched classifier training (chunked to avoid 8GB OOM)!
        del netD, optG, optD, feats_pad, labs_pad
        if device == "cuda":
            torch.cuda.empty_cache()

        by_len = {}
        for k, ax in enumerate(all_syn_x):
            by_len.setdefault(ax.size(0), []).append(k)

        cls_sub_chunk = 8 if (device == "cuda" and torch.cuda.get_device_properties(0).total_memory < 16e9) else 40
        for total_n, idxs_all in by_len.items():
            for st_i in range(0, len(idxs_all), cls_sub_chunk):
                idxs = idxs_all[st_i : st_i + cls_sub_chunk]
                sub_x = torch.stack([all_syn_x[k] for k in idxs], dim=0)
                sub_y = torch.stack([all_syn_y[k] for k in idxs], dim=0)
                sub_seeds = [seeds[k] for k in idxs]
                clf_b = train_linear_classifiers_batched(
                    sub_x, sub_y, num_classes, seeds=sub_seeds,
                    epochs=classifier_epochs, lr=classifier_lr, device=device,
                )
                with torch.no_grad():
                    for local_i, k in enumerate(idxs):
                        tx = chunk[k]["test_features"].float().to(device)
                        wk = clf_b.weight[local_i]
                        bk = clf_b.bias[local_i]
                        test_logits = (tx @ wk + bk).cpu()
                        res = {
                            "test_logits": test_logits,
                            "cls_weight": wk.detach().cpu(),
                        }
                        if chunk[k].get("return_synthetic", False):
                            res["fake_seen"] = fs_store[k]
                            res["fake_unseen"] = fu_store[k]
                        if chunk[k].get("return_generator", False):
                            res["gen_state"] = {
                                "w1": netG.fc1.weight[k].detach().cpu(), "b1": netG.fc1.bias[k].detach().cpu(),
                                "w2": netG.fc2.weight[k].detach().cpu(), "b2": netG.fc2.bias[k].detach().cpu(),
                                "w3": netG.fc3.weight[k].detach().cpu(), "b3": netG.fc3.bias[k].detach().cpu(),
                            }
                        results[chunk_start + k] = res
                del sub_x, sub_y, clf_b
                if device == "cuda":
                    torch.cuda.empty_cache()
        del netG, all_syn_x, all_syn_y
        if device == "cuda":
            torch.cuda.empty_cache()

    return results


def run_tf_vaegan_superbatch(
    jobs: list,
    epochs: int = 100,
    batch_size: int = 128,
    hidden_dim: int = 1024,
    latent_dim: int = 128,
    lr: float = 1e-4,
    critic_steps: int = 5,
    classifier_epochs: int = 50,
    aux_classifier_epochs: int = 25,
    device: str = "cuda",
    chunk_size: int = 30,
):
    """Execute heterogeneous TF-VAEGAN-style jobs in TF32 super-batches!"""
    enable_a100_tf32()
    results = [None] * len(jobs)

    for chunk_start in range(0, len(jobs), chunk_size):
        chunk = jobs[chunk_start : chunk_start + chunk_size]
        K = len(chunk)
        seeds = [int(j["seed"]) for j in chunk]
        sdim = chunk[0]["attributes"].size(1)
        vdim = chunk[0]["train_features"].size(1)
        num_classes = chunk[0]["attributes"].size(0)

        n_list = [j["train_features"].size(0) for j in chunk]
        max_n = max(n_list)
        eff_bs = min(batch_size, min(n_list))
        n_batches = max(1, int(round(sum(n_list) / len(n_list))) // eff_bs)

        feats_pad = torch.zeros(K, max_n, vdim, device=device, dtype=torch.float32)
        labs_pad = torch.zeros(K, max_n, device=device, dtype=torch.long)
        attrs_k = torch.zeros(K, num_classes, sdim, device=device, dtype=torch.float32)
        n_tensor = torch.tensor(n_list, device=device, dtype=torch.long).unsqueeze(1)
        for k, j in enumerate(chunk):
            nk = n_list[k]
            feats_pad[k, :nk] = j["train_features"].float().to(device)
            labs_pad[k, :nk] = j["train_labels"].long().to(device)
            attrs_k[k] = j["attributes"].float().to(device)

        torch.manual_seed(seeds[0] + 30013 * K + chunk_start)
        if device == "cuda":
            torch.cuda.manual_seed_all(seeds[0] + 30013 * K + chunk_start)

        # Train per-job auxiliary seen classifier (grouped by n_k)
        aux_w = torch.zeros(K, vdim, num_classes, device=device)
        aux_b = torch.zeros(K, 1, num_classes, device=device)
        by_nk = {}
        for k, nk in enumerate(n_list):
            by_nk.setdefault(nk, []).append(k)
        for nk, idxs in by_nk.items():
            sub_x = torch.stack([feats_pad[k, :nk] for k in idxs], dim=0)
            sub_y = torch.stack([labs_pad[k, :nk] for k in idxs], dim=0)
            aclf = train_linear_classifiers_batched(
                sub_x, sub_y, num_classes, seeds=[seeds[k] for k in idxs],
                epochs=aux_classifier_epochs, device=device,
            )
            for li, k in enumerate(idxs):
                aux_w[k] = aclf.weight[li].detach()
                aux_b[k] = aclf.bias[li].detach()

        enc = BatchedEncoder(K, vdim + sdim, hidden_dim, latent_dim, seeds=seeds, offset=50).to(device)
        dec = BatchedDecoder(K, latent_dim + sdim, hidden_dim, vdim, normalize_output=True, seeds=seeds, offset=60).to(device)
        disc = BatchedDiscriminator(K, sdim, vdim, hidden_dim=hidden_dim, seeds=seeds).to(device)
        opt_eg = optim.Adam(list(enc.parameters()) + list(dec.parameters()), lr=lr, betas=(0.5, 0.999), fused=(device == "cuda"))
        opt_d = optim.Adam(disc.parameters(), lr=lr, betas=(0.5, 0.999), fused=(device == "cuda"))
        k_idx = torch.arange(K, device=device).unsqueeze(1)

        for _ in range(epochs):
            scores = torch.rand(K, max_n, device=device)
            pos = torch.arange(max_n, device=device).unsqueeze(0)
            scores = scores.masked_fill(pos >= n_tensor, 2.0)
            perms = torch.argsort(scores, dim=1)
            for b in range(n_batches):
                raw_col = torch.arange(b * eff_bs, (b + 1) * eff_bs, device=device).unsqueeze(0)
                col = raw_col % n_tensor
                idx = perms[k_idx, col]
                rx = feats_pad[k_idx, idx]
                y = labs_pad[k_idx, idx]
                sem = attrs_k[k_idx, y]

                for _ in range(critic_steps):
                    opt_d.zero_grad(set_to_none=True)
                    with torch.no_grad():
                        z = torch.randn(K, eff_bs, latent_dim, device=device)
                        fx = dec(torch.cat([z, sem], dim=2))
                    alp = torch.rand(K, eff_bs, 1, device=device)
                    interp = (alp * rx + (1.0 - alp) * fx).requires_grad_(True)
                    d_i = disc(interp, sem)
                    grads = torch.autograd.grad(d_i.sum(), interp, create_graph=True, retain_graph=True, only_inputs=True)[0]
                    gp = ((grads.norm(2, dim=2) - 1.0) ** 2).mean(dim=1) * 10.0
                    d_loss = disc(fx, sem).mean(dim=(1, 2)) - disc(rx, sem).mean(dim=(1, 2)) + gp
                    d_loss.sum().backward()
                    opt_d.step()

                opt_eg.zero_grad(set_to_none=True)
                mu, lv = enc(torch.cat([rx, sem], dim=2))
                z_enc = mu + torch.randn_like(mu) * torch.exp(0.5 * lv)
                rec_x = dec(torch.cat([z_enc, sem], dim=2))
                fx = dec(torch.cat([torch.randn(K, eff_bs, latent_dim, device=device), sem], dim=2))
                recon_k = ((rec_x - rx) ** 2).mean(dim=(1, 2))
                kl_k = -0.5 * (1.0 + lv - mu.pow(2) - lv.exp()).mean(dim=(1, 2))
                adv_k = -0.5 * (disc(rec_x, sem).mean(dim=(1, 2)) + disc(fx, sem).mean(dim=(1, 2)))
                aux_rec = torch.bmm(rec_x, aux_w) + aux_b
                aux_fx = torch.bmm(fx, aux_w) + aux_b
                ce_rec = F.cross_entropy(aux_rec.reshape(-1, num_classes), y.reshape(-1), reduction="sum") / eff_bs
                ce_fx = F.cross_entropy(aux_fx.reshape(-1, num_classes), y.reshape(-1), reduction="sum") / eff_bs
                eg_loss = (10.0 * recon_k + 0.01 * kl_k + 1.0 * adv_k).sum() + 0.05 * (ce_rec + ce_fx)
                eg_loss.backward()
                opt_eg.step()

        dec.eval()
        all_syn_x, all_syn_y = [], []
        with torch.no_grad():
            for k, j in enumerate(chunk):
                ns = int(j.get("fake_seen_per_class", 50))
                nu = int(j.get("fake_unseen_per_class", 1000))
                ak = attrs_k[k]
                w1, b1 = dec.fc1.weight[k], dec.fc1.bias[k]
                w2, b2 = dec.fc2.weight[k], dec.fc2.bias[k]
                w3, b3 = dec.fc3.weight[k], dec.fc3.bias[k]

                def gen_dec(cls_list, n_per):
                    if n_per <= 0 or len(cls_list) == 0:
                        return torch.empty(0, vdim, device=device), torch.empty(0, dtype=torch.long, device=device)
                    cids = torch.tensor(list(cls_list), device=device, dtype=torch.long).repeat_interleave(n_per)
                    h = torch.cat([torch.randn(cids.size(0), latent_dim, device=device), ak[cids]], dim=1)
                    h = F.leaky_relu(h @ w1 + b1, 0.2, inplace=True)
                    h = F.leaky_relu(h @ w2 + b2, 0.2, inplace=True)
                    return F.normalize(h @ w3 + b3, p=2, dim=1), cids

                fs_x, fs_y = gen_dec(j["seen_classes"], ns)
                fu_x, fu_y = gen_dec(j["unseen_classes"], nu)
                all_syn_x.append(torch.cat([feats_pad[k, : n_list[k]], fs_x, fu_x], dim=0))
                all_syn_y.append(torch.cat([labs_pad[k, : n_list[k]], fs_y, fu_y], dim=0))

        by_len = {}
        for k, ax in enumerate(all_syn_x):
            by_len.setdefault(ax.size(0), []).append(k)
        for total_n, idxs in by_len.items():
            sub_x = torch.stack([all_syn_x[k] for k in idxs], dim=0)
            sub_y = torch.stack([all_syn_y[k] for k in idxs], dim=0)
            clf_b = train_linear_classifiers_batched(
                sub_x, sub_y, num_classes, seeds=[seeds[k] for k in idxs],
                epochs=classifier_epochs, device=device,
            )
            with torch.no_grad():
                for li, k in enumerate(idxs):
                    tx = chunk[k]["test_features"].float().to(device)
                    results[chunk_start + k] = {
                        "test_logits": (tx @ clf_b.weight[li] + clf_b.bias[li]).cpu(),
                        "cls_weight": clf_b.weight[li].detach().cpu(),
                    }
    return results


def run_cada_vae_superbatch(
    jobs: list,
    epochs: int = 100,
    batch_size: int = 128,
    hidden_dim: int = 1024,
    latent_dim: int = 128,
    lr: float = 1e-4,
    classifier_epochs: int = 50,
    device: str = "cuda",
    chunk_size: int = 40,
):
    """Execute heterogeneous CADA-VAE-style jobs in TF32 super-batches!"""
    enable_a100_tf32()
    results = [None] * len(jobs)

    for chunk_start in range(0, len(jobs), chunk_size):
        chunk = jobs[chunk_start : chunk_start + chunk_size]
        K = len(chunk)
        seeds = [int(j["seed"]) for j in chunk]
        sdim = chunk[0]["attributes"].size(1)
        vdim = chunk[0]["train_features"].size(1)
        num_classes = chunk[0]["attributes"].size(0)

        n_list = [j["train_features"].size(0) for j in chunk]
        max_n = max(n_list)
        eff_bs = min(batch_size, min(n_list))
        n_batches = max(1, int(round(sum(n_list) / len(n_list))) // eff_bs)

        feats_pad = torch.zeros(K, max_n, vdim, device=device, dtype=torch.float32)
        labs_pad = torch.zeros(K, max_n, device=device, dtype=torch.long)
        attrs_k = torch.zeros(K, num_classes, sdim, device=device, dtype=torch.float32)
        n_tensor = torch.tensor(n_list, device=device, dtype=torch.long).unsqueeze(1)
        for k, j in enumerate(chunk):
            nk = n_list[k]
            feats_pad[k, :nk] = j["train_features"].float().to(device)
            labs_pad[k, :nk] = j["train_labels"].long().to(device)
            attrs_k[k] = j["attributes"].float().to(device)

        torch.manual_seed(seeds[0] + 20011 * K + chunk_start)
        if device == "cuda":
            torch.cuda.manual_seed_all(seeds[0] + 20011 * K + chunk_start)

        v_enc = BatchedEncoder(K, vdim, hidden_dim, latent_dim, seeds=seeds, offset=10).to(device)
        s_enc = BatchedEncoder(K, sdim, hidden_dim, latent_dim, seeds=seeds, offset=20).to(device)
        v_dec = BatchedDecoder(K, latent_dim, hidden_dim, vdim, normalize_output=True, seeds=seeds, offset=30).to(device)
        s_dec = BatchedDecoder(K, latent_dim, hidden_dim, sdim, normalize_output=False, seeds=seeds, offset=40).to(device)
        params = list(v_enc.parameters()) + list(s_enc.parameters()) + list(v_dec.parameters()) + list(s_dec.parameters())
        opt = optim.Adam(params, lr=lr, fused=(device == "cuda"))
        k_idx = torch.arange(K, device=device).unsqueeze(1)

        def kl_k(mu, lv):
            return -0.5 * (1.0 + lv - mu.pow(2) - lv.exp()).mean(dim=(1, 2))

        for _ in range(epochs):
            scores = torch.rand(K, max_n, device=device)
            pos = torch.arange(max_n, device=device).unsqueeze(0)
            scores = scores.masked_fill(pos >= n_tensor, 2.0)
            perms = torch.argsort(scores, dim=1)
            for b in range(n_batches):
                raw_col = torch.arange(b * eff_bs, (b + 1) * eff_bs, device=device).unsqueeze(0)
                col = raw_col % n_tensor
                idx = perms[k_idx, col]
                rx = feats_pad[k_idx, idx]
                sem = attrs_k[k_idx, labs_pad[k_idx, idx]]
                vx_mu, vx_lv = v_enc(rx)
                se_mu, se_lv = s_enc(sem)
                zv = vx_mu + torch.randn_like(vx_mu) * torch.exp(0.5 * vx_lv)
                zs = se_mu + torch.randn_like(se_mu) * torch.exp(0.5 * se_lv)
                recon = ((v_dec(zv) - rx) ** 2).mean(dim=(1, 2)) + ((s_dec(zs) - sem) ** 2).mean(dim=(1, 2))
                cross = ((v_dec(zs) - rx) ** 2).mean(dim=(1, 2)) + ((s_dec(zv) - sem) ** 2).mean(dim=(1, 2))
                align = ((vx_mu - se_mu) ** 2).mean(dim=(1, 2)) + ((vx_lv - se_lv) ** 2).mean(dim=(1, 2))
                loss_k = recon + 0.25 * cross + 1.0 * align + 0.01 * (kl_k(vx_mu, vx_lv) + kl_k(se_mu, se_lv))
                opt.zero_grad(set_to_none=True)
                loss_k.sum().backward()
                opt.step()

        s_enc.eval(); v_dec.eval()
        all_syn_x, all_syn_y = [], []
        with torch.no_grad():
            for k, j in enumerate(chunk):
                ns = int(j.get("fake_seen_per_class", 50))
                nu = int(j.get("fake_unseen_per_class", 1000))
                ak = attrs_k[k]

                def gen_cada(cls_list, n_per):
                    if n_per <= 0 or len(cls_list) == 0:
                        return torch.empty(0, vdim, device=device), torch.empty(0, dtype=torch.long, device=device)
                    cids = torch.tensor(list(cls_list), device=device, dtype=torch.long).repeat_interleave(n_per)
                    h = F.leaky_relu(ak[cids] @ s_enc.fc1.weight[k] + s_enc.fc1.bias[k], 0.2, inplace=True)
                    h = F.leaky_relu(h @ s_enc.fc2.weight[k] + s_enc.fc2.bias[k], 0.2, inplace=True)
                    mu = h @ s_enc.mu.weight[k] + s_enc.mu.bias[k]
                    lv = (h @ s_enc.logvar.weight[k] + s_enc.logvar.bias[k]).clamp(-8.0, 8.0)
                    z = mu + torch.randn_like(mu) * torch.exp(0.5 * lv)
                    d = F.leaky_relu(z @ v_dec.fc1.weight[k] + v_dec.fc1.bias[k], 0.2, inplace=True)
                    d = F.leaky_relu(d @ v_dec.fc2.weight[k] + v_dec.fc2.bias[k], 0.2, inplace=True)
                    return F.normalize(d @ v_dec.fc3.weight[k] + v_dec.fc3.bias[k], p=2, dim=1), cids

                fs_x, fs_y = gen_cada(j["seen_classes"], ns)
                fu_x, fu_y = gen_cada(j["unseen_classes"], nu)
                all_syn_x.append(torch.cat([feats_pad[k, : n_list[k]], fs_x, fu_x], dim=0))
                all_syn_y.append(torch.cat([labs_pad[k, : n_list[k]], fs_y, fu_y], dim=0))

        by_len = {}
        for k, ax in enumerate(all_syn_x):
            by_len.setdefault(ax.size(0), []).append(k)
        for total_n, idxs in by_len.items():
            sub_x = torch.stack([all_syn_x[k] for k in idxs], dim=0)
            sub_y = torch.stack([all_syn_y[k] for k in idxs], dim=0)
            clf_b = train_linear_classifiers_batched(
                sub_x, sub_y, num_classes, seeds=[seeds[k] for k in idxs],
                epochs=classifier_epochs, device=device,
            )
            with torch.no_grad():
                for li, k in enumerate(idxs):
                    tx = chunk[k]["test_features"].float().to(device)
                    results[chunk_start + k] = {
                        "test_logits": (tx @ clf_b.weight[li] + clf_b.bias[li]).cpu(),
                        "cls_weight": clf_b.weight[li].detach().cpu(),
                    }
    return results
