"""Mathematically identical vectorized K-model batched trainers (torch.bmm) for A100 throughput.

Every slice k in [0, K) is a completely independent model with its own:
  - Per-seed Kaiming-uniform weight initialization
  - Per-seed random mini-batch permutation
  - Per-seed Gaussian noise draws
  - Independent element-wise Adam optimizer moments (zero cross-model interaction)
  - Exact per-model gradient scale (summing per-model means -> dL_total/dtheta_k == dL_k/dtheta_k!)
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim


class BatchedLinear(nn.Module):
    def __init__(self, K: int, in_features: int, out_features: int, seeds=None):
        super().__init__()
        self.K = K
        self.in_features = in_features
        self.out_features = out_features
        self.weight = nn.Parameter(torch.empty(K, in_features, out_features))
        self.bias = nn.Parameter(torch.empty(K, 1, out_features))
        bound = 1.0 / math.sqrt(in_features)
        for k in range(K):
            gen = torch.Generator()
            if seeds is not None:
                gen.manual_seed(int(seeds[k]))
            w = torch.empty(out_features, in_features)
            nn.init.kaiming_uniform_(w, a=math.sqrt(5), generator=gen)
            self.weight.data[k].copy_(w.T)
            b = torch.empty(1, out_features)
            nn.init.uniform_(b, -bound, bound, generator=gen)
            self.bias.data[k].copy_(b)

    def forward(self, x):
        # x: (K, B, in_features) -> (K, B, out_features)
        return torch.bmm(x, self.weight) + self.bias


class BatchedGenerator(nn.Module):
    def __init__(self, K, semantic_dim, noise_dim, visual_dim, hidden_dim=1024, seeds=None):
        super().__init__()
        s1 = [s * 101 + 1 for s in seeds] if seeds is not None else None
        s2 = [s * 101 + 2 for s in seeds] if seeds is not None else None
        s3 = [s * 101 + 3 for s in seeds] if seeds is not None else None
        self.fc1 = BatchedLinear(K, semantic_dim + noise_dim, hidden_dim, s1)
        self.fc2 = BatchedLinear(K, hidden_dim, hidden_dim, s2)
        self.fc3 = BatchedLinear(K, hidden_dim, visual_dim, s3)

    def forward(self, noise, semantics):
        h = torch.cat([noise, semantics], dim=2)
        h = F.leaky_relu(self.fc1(h), 0.2, inplace=True)
        h = F.leaky_relu(self.fc2(h), 0.2, inplace=True)
        return F.normalize(self.fc3(h), p=2, dim=2)


class BatchedDiscriminator(nn.Module):
    def __init__(self, K, semantic_dim, visual_dim, hidden_dim=1024, seeds=None):
        super().__init__()
        s1 = [s * 101 + 11 for s in seeds] if seeds is not None else None
        s2 = [s * 101 + 12 for s in seeds] if seeds is not None else None
        s3 = [s * 101 + 13 for s in seeds] if seeds is not None else None
        self.fc1 = BatchedLinear(K, visual_dim + semantic_dim, hidden_dim, s1)
        self.fc2 = BatchedLinear(K, hidden_dim, hidden_dim, s2)
        self.fc3 = BatchedLinear(K, hidden_dim, 1, s3)

    def forward(self, visual, semantics):
        h = torch.cat([visual, semantics], dim=2)
        h = F.leaky_relu(self.fc1(h), 0.2, inplace=True)
        h = F.leaky_relu(self.fc2(h), 0.2, inplace=True)
        return self.fc3(h)


class BatchedEncoder(nn.Module):
    def __init__(self, K, input_dim, hidden_dim, latent_dim, seeds=None, offset=20):
        super().__init__()
        s1 = [s * 101 + offset + 1 for s in seeds] if seeds is not None else None
        s2 = [s * 101 + offset + 2 for s in seeds] if seeds is not None else None
        s3 = [s * 101 + offset + 3 for s in seeds] if seeds is not None else None
        s4 = [s * 101 + offset + 4 for s in seeds] if seeds is not None else None
        self.fc1 = BatchedLinear(K, input_dim, hidden_dim, s1)
        self.fc2 = BatchedLinear(K, hidden_dim, hidden_dim, s2)
        self.mu = BatchedLinear(K, hidden_dim, latent_dim, s3)
        self.logvar = BatchedLinear(K, hidden_dim, latent_dim, s4)

    def forward(self, x):
        h = F.leaky_relu(self.fc1(x), 0.2, inplace=True)
        h = F.leaky_relu(self.fc2(h), 0.2, inplace=True)
        return self.mu(h), self.logvar(h).clamp(-8.0, 8.0)


class BatchedDecoder(nn.Module):
    def __init__(self, K, in_dim, hidden_dim, out_dim, normalize_output=False, seeds=None, offset=30):
        super().__init__()
        self.normalize_output = normalize_output
        s1 = [s * 101 + offset + 1 for s in seeds] if seeds is not None else None
        s2 = [s * 101 + offset + 2 for s in seeds] if seeds is not None else None
        s3 = [s * 101 + offset + 3 for s in seeds] if seeds is not None else None
        self.fc1 = BatchedLinear(K, in_dim, hidden_dim, s1)
        self.fc2 = BatchedLinear(K, hidden_dim, hidden_dim, s2)
        self.fc3 = BatchedLinear(K, hidden_dim, out_dim, s3)

    def forward(self, x):
        h = F.leaky_relu(self.fc1(x), 0.2, inplace=True)
        h = F.leaky_relu(self.fc2(h), 0.2, inplace=True)
        out = self.fc3(h)
        if self.normalize_output:
            out = F.normalize(out, p=2, dim=2)
        return out


def _batched_lsp(semantics, fake_feats, labels, variant: str):
    """Per-model structural loss of shape (K,)."""
    K, B, _ = fake_feats.shape
    if variant == "none":
        return torch.zeros(K, device=fake_feats.device)

    a = F.normalize(semantics, p=2, dim=2)
    x = F.normalize(fake_feats, p=2, dim=2)
    s_sem = torch.bmm(a, a.transpose(1, 2))
    s_vis = torch.bmm(x, x.transpose(1, 2))

    if variant == "orig":
        return ((s_sem - s_vis) ** 2).mean(dim=(1, 2))

    cross_mask = (labels.unsqueeze(2) != labels.unsqueeze(1))  # (K, B, B)
    mask_f = cross_mask.float()
    denom = mask_f.sum(dim=(1, 2)).clamp_min(1.0)

    if variant == "cross":
        return (((s_sem - s_vis) ** 2) * mask_f).sum(dim=(1, 2)) / denom

    if variant == "centered":
        # Per-model z-scored Pearson correlation over cross-class pairs
        m_sem = (s_sem * mask_f).sum(dim=(1, 2), keepdim=True) / denom.view(K, 1, 1)
        m_vis = (s_vis * mask_f).sum(dim=(1, 2), keepdim=True) / denom.view(K, 1, 1)
        d_sem = (s_sem - m_sem) * mask_f
        d_vis = (s_vis - m_vis) * mask_f
        std_sem = torch.sqrt((d_sem ** 2).sum(dim=(1, 2)) / denom + 1e-8)
        std_vis = torch.sqrt((d_vis ** 2).sum(dim=(1, 2)) / denom + 1e-8)
        cov = (d_sem * d_vis).sum(dim=(1, 2)) / denom
        corr = (cov / (std_sem * std_vis).clamp_min(1e-6)).clamp(-1.0, 1.0)
        return 1.0 - corr

    if variant == "rank":
        losses = []
        for k in range(K):
            v_sem = s_sem[k][cross_mask[k]]
            v_vis = s_vis[k][cross_mask[k]]
            if v_sem.numel() < 2:
                losses.append(torch.zeros((), device=fake_feats.device))
                continue
            n_pairs = min(2048, v_sem.numel())
            idx1 = torch.randint(0, v_sem.numel(), (n_pairs,), device=fake_feats.device)
            idx2 = torch.randint(0, v_sem.numel(), (n_pairs,), device=fake_feats.device)
            diff_sem = v_sem[idx1] - v_sem[idx2]
            diff_vis = v_vis[idx1] - v_vis[idx2]
            valid = diff_sem.abs() > 0.02
            if not valid.any():
                losses.append(torch.zeros((), device=fake_feats.device))
            else:
                losses.append(F.softplus(-10.0 * torch.sign(diff_sem[valid]) * diff_vis[valid]).mean())
        return torch.stack(losses, dim=0)

    raise ValueError(f"Unknown lsp variant: {variant}")


def _batched_lcon(fake_feats, real_feats, labels, tau=0.1):
    """Per-model InfoNCE contrastive loss of shape (K,)."""
    f = F.normalize(fake_feats, p=2, dim=2)
    r = F.normalize(real_feats, p=2, dim=2)
    sim = torch.bmm(f, r.transpose(1, 2)) / tau
    mask = (labels.unsqueeze(2) == labels.unsqueeze(1)).float()
    sim_max = sim.max(dim=2, keepdim=True).values.detach()
    logits = sim - sim_max
    log_prob = logits - torch.log(torch.exp(logits).sum(dim=2, keepdim=True))
    mean_log_pos = (mask * log_prob).sum(dim=2) / mask.sum(dim=2).clamp_min(1.0)
    return -mean_log_pos.mean(dim=1)


def train_linear_classifiers_batched(all_feats_k, all_labels_k, num_classes, seeds, epochs=50, batch_size=64, lr=1e-3, device="cuda"):
    """Train K independent linear classifiers simultaneously.

    all_feats_k: (K, N, D) on device
    all_labels_k: (K, N) on device
    Returns BatchedLinear (K, D, num_classes).
    """
    K, N, D = all_feats_k.shape
    clf = BatchedLinear(K, D, num_classes, seeds=[s * 307 + 7 for s in seeds]).to(device)
    opt = optim.Adam(clf.parameters(), lr=lr, fused=(device == "cuda"))
    k_idx = torch.arange(K, device=device).unsqueeze(1)
    for _ in range(epochs):
        # Independent random permutation per model k
        perms = torch.argsort(torch.rand(K, N, device=device), dim=1)
        for start in range(0, N, batch_size):
            idx = perms[:, start : start + batch_size]
            bs = idx.size(1)
            bx = all_feats_k[k_idx, idx]  # (K, bs, D)
            by = all_labels_k[k_idx, idx]  # (K, bs)
            opt.zero_grad(set_to_none=True)
            logits = clf(bx)  # (K, bs, C)
            # Divide by bs (NOT K*bs) so each model k gets exact mean-CE gradient!
            loss = F.cross_entropy(logits.reshape(-1, num_classes), by.reshape(-1), reduction="sum") / bs
            loss.backward()
            opt.step()
    clf.eval()
    return clf


def eval_batched_classifier_logits(clf: BatchedLinear, test_features: torch.Tensor, device="cuda"):
    """Return list of K tensors each of shape (N_test, C)."""
    x = test_features.float().to(device).unsqueeze(0).expand(clf.K, -1, -1)
    with torch.no_grad():
        out = clf(x)  # (K, N_test, C)
    return [out[k] for k in range(clf.K)]


def train_spcgan_batched(
    train_features: torch.Tensor,
    train_labels: torch.Tensor,
    attributes: torch.Tensor,
    seen_classes,
    unseen_classes,
    seeds,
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
    return_synthetic: bool = False,
):
    """Train K = len(seeds) independent SPCGAN models + linear classifiers in one batched pass!"""
    K = len(seeds)
    torch.manual_seed(int(seeds[0]) + 10007 * K)
    if device == "cuda":
        torch.cuda.manual_seed_all(int(seeds[0]) + 10007 * K)

    feats_gpu = train_features.float().to(device)
    labels_gpu = train_labels.long().to(device)
    attrs_gpu = attributes.float().to(device)
    N, vdim = feats_gpu.shape
    sdim = attrs_gpu.size(1)
    num_classes = attrs_gpu.size(0)
    eff_bs = min(batch_size, N)
    n_batches = N // eff_bs if N >= eff_bs else 1

    netG = BatchedGenerator(K, sdim, noise_dim, vdim, hidden_dim=hidden_dim, seeds=seeds).to(device)
    netD = BatchedDiscriminator(K, sdim, vdim, hidden_dim=hidden_dim, seeds=seeds).to(device)
    optG = optim.Adam(netG.parameters(), lr=lr, betas=(0.5, 0.999), fused=(device == "cuda"))
    optD = optim.Adam(netD.parameters(), lr=lr, betas=(0.5, 0.999), fused=(device == "cuda"))

    for _ in range(epochs):
        perms = torch.argsort(torch.rand(K, N, device=device), dim=1)
        for b in range(n_batches):
            idx = perms[:, b * eff_bs : (b + 1) * eff_bs]  # (K, B)
            real_x = feats_gpu[idx]  # (K, B, D)
            labs = labels_gpu[idx]   # (K, B)
            sem = attrs_gpu[labs]    # (K, B, S)
            bs = real_x.size(1)

            for _ in range(critic_steps):
                optD.zero_grad(set_to_none=True)
                with torch.no_grad():
                    z = torch.randn(K, bs, noise_dim, device=device)
                    fake_x = netG(z, sem)
                alp = torch.rand(K, bs, 1, device=device)
                interp = (alp * real_x + (1.0 - alp) * fake_x).requires_grad_(True)
                d_interp = netD(interp, sem)
                grads = torch.autograd.grad(
                    outputs=d_interp.sum(),
                    inputs=interp,
                    create_graph=True,
                    retain_graph=True,
                    only_inputs=True,
                )[0]
                gp = ((grads.norm(2, dim=2) - 1.0) ** 2).mean(dim=1) * lambda_gp
                d_loss_k = netD(fake_x, sem).mean(dim=(1, 2)) - netD(real_x, sem).mean(dim=(1, 2)) + gp
                d_loss_k.sum().backward()
                optD.step()

            optG.zero_grad(set_to_none=True)
            z = torch.randn(K, bs, noise_dim, device=device)
            fake_x = netG(z, sem)
            g_wgan = -netD(fake_x, sem).mean(dim=(1, 2))
            loss_sp = _batched_lsp(sem, fake_x, labs, lsp_variant) if (alpha > 0 and lsp_variant != "none") else torch.zeros(K, device=device)
            loss_con = _batched_lcon(fake_x, real_x, labs, tau=tau_con) if (use_lcon and beta > 0) else torch.zeros(K, device=device)
            g_loss_k = g_wgan + alpha * loss_sp + beta * loss_con
            g_loss_k.sum().backward()
            optG.step()

    # Generate synthetic features for all K models simultaneously!
    netG.eval()
    syn_feats_parts = []
    syn_labels_parts = []
    with torch.no_grad():
        for classes_grp, n_per in [(seen_classes, fake_seen_per_class), (unseen_classes, fake_unseen_per_class)]:
            if n_per <= 0 or len(classes_grp) == 0:
                continue
            cls_ids = torch.tensor(list(classes_grp), device=device, dtype=torch.long).repeat_interleave(n_per)
            sem_all = attrs_gpu[cls_ids].unsqueeze(0).expand(K, -1, -1)  # (K, M, S)
            z_all = torch.randn(K, cls_ids.size(0), noise_dim, device=device)
            # Chunk if huge
            chunks = []
            for st in range(0, cls_ids.size(0), 2048):
                chunks.append(F.normalize(netG(z_all[:, st : st + 2048], sem_all[:, st : st + 2048]), p=2, dim=2))
            syn_feats_parts.append(torch.cat(chunks, dim=1))
            syn_labels_parts.append(cls_ids.unsqueeze(0).expand(K, -1))

    real_k = feats_gpu.unsqueeze(0).expand(K, -1, -1)
    real_y_k = labels_gpu.unsqueeze(0).expand(K, -1)
    all_x_k = torch.cat([real_k] + syn_feats_parts, dim=1)
    all_y_k = torch.cat([real_y_k] + syn_labels_parts, dim=1)

    clf = train_linear_classifiers_batched(
        all_x_k, all_y_k, num_classes, seeds=seeds,
        epochs=classifier_epochs, lr=classifier_lr, device=device,
    )
    if return_synthetic:
        fs_x = syn_feats_parts[0].cpu() if fake_seen_per_class > 0 else torch.empty(K, 0, vdim)
        fs_y = syn_labels_parts[0].cpu() if fake_seen_per_class > 0 else torch.empty(K, 0, dtype=torch.long)
        fu_idx = 1 if fake_seen_per_class > 0 else 0
        fu_x = syn_feats_parts[fu_idx].cpu() if fake_unseen_per_class > 0 else torch.empty(K, 0, vdim)
        fu_y = syn_labels_parts[fu_idx].cpu() if fake_unseen_per_class > 0 else torch.empty(K, 0, dtype=torch.long)
        return netG, clf, (fs_x, fs_y), (fu_x, fu_y)
    return netG, clf


def train_cada_vae_batched(
    pack: dict, seeds, epochs=100, batch_size=128, lr=1e-4, hidden_dim=1024, latent_dim=128,
    fake_seen_per_class=50, fake_unseen_per_class=1000, classifier_epochs=50, device="cuda",
):
    K = len(seeds)
    torch.manual_seed(int(seeds[0]) + 20011 * K)
    if device == "cuda":
        torch.cuda.manual_seed_all(int(seeds[0]) + 20011 * K)

    feats_gpu = pack["train_features"].float().to(device)
    labels_gpu = pack["train_labels"].long().to(device)
    attrs_gpu = pack["attributes"].float().to(device)
    N, vdim = feats_gpu.shape
    sdim = attrs_gpu.size(1)
    num_classes = attrs_gpu.size(0)
    eff_bs = min(batch_size, N)
    n_batches = N // eff_bs if N >= eff_bs else 1

    v_enc = BatchedEncoder(K, vdim, hidden_dim, latent_dim, seeds=seeds, offset=10).to(device)
    s_enc = BatchedEncoder(K, sdim, hidden_dim, latent_dim, seeds=seeds, offset=20).to(device)
    v_dec = BatchedDecoder(K, latent_dim, hidden_dim, vdim, normalize_output=True, seeds=seeds, offset=30).to(device)
    s_dec = BatchedDecoder(K, latent_dim, hidden_dim, sdim, normalize_output=False, seeds=seeds, offset=40).to(device)
    params = list(v_enc.parameters()) + list(s_enc.parameters()) + list(v_dec.parameters()) + list(s_dec.parameters())
    opt = optim.Adam(params, lr=lr, fused=(device == "cuda"))

    def kl_k(mu, lv):
        return -0.5 * (1.0 + lv - mu.pow(2) - lv.exp()).mean(dim=(1, 2))

    for _ in range(epochs):
        perms = torch.argsort(torch.rand(K, N, device=device), dim=1)
        for b in range(n_batches):
            idx = perms[:, b * eff_bs : (b + 1) * eff_bs]
            rx = feats_gpu[idx]
            sem = attrs_gpu[labels_gpu[idx]]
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
    syn_x, syn_y = [], []
    with torch.no_grad():
        for cls_grp, n_per in [(pack["seen_classes"], fake_seen_per_class), (pack["unseen_classes"], fake_unseen_per_class)]:
            if n_per <= 0 or len(cls_grp) == 0:
                continue
            cls_ids = torch.tensor(list(cls_grp), device=device, dtype=torch.long).repeat_interleave(n_per)
            sem_all = attrs_gpu[cls_ids].unsqueeze(0).expand(K, -1, -1)
            mu, lv = s_enc(sem_all)
            z = mu + torch.randn_like(mu) * torch.exp(0.5 * lv)
            syn_x.append(v_dec(z))
            syn_y.append(cls_ids.unsqueeze(0).expand(K, -1))

    all_x = torch.cat([feats_gpu.unsqueeze(0).expand(K, -1, -1)] + syn_x, dim=1)
    all_y = torch.cat([labels_gpu.unsqueeze(0).expand(K, -1)] + syn_y, dim=1)
    return train_linear_classifiers_batched(all_x, all_y, num_classes, seeds=seeds, epochs=classifier_epochs, device=device)


def train_tf_vaegan_batched(
    pack: dict, seeds, epochs=100, batch_size=128, lr=1e-4, hidden_dim=1024, latent_dim=128,
    critic_steps=5, fake_seen_per_class=50, fake_unseen_per_class=1000,
    classifier_epochs=50, aux_classifier_epochs=25, device="cuda",
):
    K = len(seeds)
    torch.manual_seed(int(seeds[0]) + 30013 * K)
    if device == "cuda":
        torch.cuda.manual_seed_all(int(seeds[0]) + 30013 * K)

    feats_gpu = pack["train_features"].float().to(device)
    labels_gpu = pack["train_labels"].long().to(device)
    attrs_gpu = pack["attributes"].float().to(device)
    N, vdim = feats_gpu.shape
    sdim = attrs_gpu.size(1)
    num_classes = attrs_gpu.size(0)
    eff_bs = min(batch_size, N)
    n_batches = N // eff_bs if N >= eff_bs else 1

    enc = BatchedEncoder(K, vdim + sdim, hidden_dim, latent_dim, seeds=seeds, offset=50).to(device)
    dec = BatchedDecoder(K, latent_dim + sdim, hidden_dim, vdim, normalize_output=True, seeds=seeds, offset=60).to(device)
    disc = BatchedDiscriminator(K, sdim, vdim, hidden_dim=hidden_dim, seeds=seeds).to(device)
    opt_eg = optim.Adam(list(enc.parameters()) + list(dec.parameters()), lr=lr, betas=(0.5, 0.999), fused=(device == "cuda"))
    opt_d = optim.Adam(disc.parameters(), lr=lr, betas=(0.5, 0.999), fused=(device == "cuda"))

    aux_clf = train_linear_classifiers_batched(
        feats_gpu.unsqueeze(0).expand(K, -1, -1),
        labels_gpu.unsqueeze(0).expand(K, -1),
        num_classes, seeds=seeds, epochs=aux_classifier_epochs, device=device,
    )
    for p in aux_clf.parameters():
        p.requires_grad_(False)

    for _ in range(epochs):
        perms = torch.argsort(torch.rand(K, N, device=device), dim=1)
        for b in range(n_batches):
            idx = perms[:, b * eff_bs : (b + 1) * eff_bs]
            rx = feats_gpu[idx]
            y = labels_gpu[idx]
            sem = attrs_gpu[y]
            bs = rx.size(1)

            for _ in range(critic_steps):
                opt_d.zero_grad(set_to_none=True)
                with torch.no_grad():
                    z = torch.randn(K, bs, latent_dim, device=device)
                    fx = dec(torch.cat([z, sem], dim=2))
                alp = torch.rand(K, bs, 1, device=device)
                interp = (alp * rx + (1.0 - alp) * fx).requires_grad_(True)
                d_i = disc(interp, sem)
                grads = torch.autograd.grad(d_i.sum(), interp, create_graph=True, retain_graph=True, only_inputs=True)[0]
                gp = ((grads.norm(2, dim=2) - 1.0) ** 2).mean(dim=1) * 10.0
                d_loss_k = disc(fx, sem).mean(dim=(1, 2)) - disc(rx, sem).mean(dim=(1, 2)) + gp
                d_loss_k.sum().backward()
                opt_d.step()

            opt_eg.zero_grad(set_to_none=True)
            mu, lv = enc(torch.cat([rx, sem], dim=2))
            z_enc = mu + torch.randn_like(mu) * torch.exp(0.5 * lv)
            rec_x = dec(torch.cat([z_enc, sem], dim=2))
            z_r = torch.randn(K, bs, latent_dim, device=device)
            fx = dec(torch.cat([z_r, sem], dim=2))
            recon_k = ((rec_x - rx) ** 2).mean(dim=(1, 2))
            kl_k = -0.5 * (1.0 + lv - mu.pow(2) - lv.exp()).mean(dim=(1, 2))
            adv_k = -0.5 * (disc(rec_x, sem).mean(dim=(1, 2)) + disc(fx, sem).mean(dim=(1, 2)))
            ce_rec = F.cross_entropy(aux_clf(rec_x).reshape(-1, num_classes), y.reshape(-1), reduction="sum") / bs
            ce_fake = F.cross_entropy(aux_clf(fx).reshape(-1, num_classes), y.reshape(-1), reduction="sum") / bs
            eg_loss = (10.0 * recon_k + 0.01 * kl_k + 1.0 * adv_k).sum() + 0.1 * 0.5 * (ce_rec + ce_fake)
            eg_loss.backward()
            opt_eg.step()

    dec.eval()
    syn_x, syn_y = [], []
    with torch.no_grad():
        for cls_grp, n_per in [(pack["seen_classes"], fake_seen_per_class), (pack["unseen_classes"], fake_unseen_per_class)]:
            if n_per <= 0 or len(cls_grp) == 0:
                continue
            cls_ids = torch.tensor(list(cls_grp), device=device, dtype=torch.long).repeat_interleave(n_per)
            sem_all = attrs_gpu[cls_ids].unsqueeze(0).expand(K, -1, -1)
            z_all = torch.randn(K, cls_ids.size(0), latent_dim, device=device)
            syn_x.append(dec(torch.cat([z_all, sem_all], dim=2)))
            syn_y.append(cls_ids.unsqueeze(0).expand(K, -1))

    all_x = torch.cat([feats_gpu.unsqueeze(0).expand(K, -1, -1)] + syn_x, dim=1)
    all_y = torch.cat([labels_gpu.unsqueeze(0).expand(K, -1)] + syn_y, dim=1)
    return train_linear_classifiers_batched(all_x, all_y, num_classes, seeds=seeds, epochs=classifier_epochs, device=device)
