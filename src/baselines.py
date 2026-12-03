import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader

from .classifier import evaluate_classifier, train_classifier
from .dataset import FeatureDataset, generate_synthetic_data
from .losses import calc_gradient_penalty
from .model import Discriminator, Generator
from .train import train_spcgan


def evaluate_predictions(preds, labels, seen_classes, unseen_classes):
    seen = set(int(c) for c in seen_classes)
    unseen = set(int(c) for c in unseen_classes)

    seen_mask = torch.tensor([int(label) in seen for label in labels], device=labels.device)
    unseen_mask = torch.tensor([int(label) in unseen for label in labels], device=labels.device)

    seen_total = int(seen_mask.sum().item())
    unseen_total = int(unseen_mask.sum().item())
    seen_acc = (
        (preds[seen_mask] == labels[seen_mask]).float().mean().item()
        if seen_total > 0
        else 0.0
    )
    unseen_acc = (
        (preds[unseen_mask] == labels[unseen_mask]).float().mean().item()
        if unseen_total > 0
        else 0.0
    )
    harmonic = (
        2 * seen_acc * unseen_acc / (seen_acc + unseen_acc)
        if seen_acc + unseen_acc > 0
        else 0.0
    )
    return seen_acc, unseen_acc, harmonic


def clip_cosine_baseline(
    feature_pack,
    calibration_gamma=0.0,
    device="cuda",
    log_prefix="CLIP Cosine",
):
    test_features = F.normalize(feature_pack["test_features"].float(), p=2, dim=1).to(device)
    attributes = F.normalize(feature_pack["attributes"].float(), p=2, dim=1).to(device)
    test_labels = feature_pack["test_labels"].long().to(device)

    logits = test_features.matmul(attributes.T)
    if calibration_gamma != 0:
        seen_indices = torch.tensor(
            list(feature_pack["seen_classes"]), device=device, dtype=torch.long
        )
        logits[:, seen_indices] -= calibration_gamma

    preds = logits.argmax(dim=1)
    seen_acc, unseen_acc, harmonic = evaluate_predictions(
        preds,
        test_labels,
        feature_pack["seen_classes"],
        feature_pack["unseen_classes"],
    )
    print(
        f"[{log_prefix}] Results: S={seen_acc * 100:.2f}% | "
        f"U={unseen_acc * 100:.2f}% | H={harmonic * 100:.2f}%"
    )
    return {
        "seen_acc": seen_acc,
        "unseen_acc": unseen_acc,
        "harmonic": harmonic,
    }


def _calibrate_logits(logits, seen_classes, calibration_gamma):
    if calibration_gamma == 0:
        return logits
    calibrated = logits.clone()
    seen_indices = torch.tensor(list(seen_classes), device=logits.device, dtype=torch.long)
    calibrated[:, seen_indices] -= calibration_gamma
    return calibrated


def eszsl_baseline(
    feature_pack,
    regularization=1e-3,
    semantic_regularization=1e-3,
    calibration_gamma=0.0,
    device="cuda",
    log_prefix="ESZSL-style",
):
    """Classical ESZSL-style compatibility baseline on frozen features."""
    train_features = F.normalize(feature_pack["train_features"].float(), p=2, dim=1).to(device)
    test_features = F.normalize(feature_pack["test_features"].float(), p=2, dim=1).to(device)
    attributes = F.normalize(feature_pack["attributes"].float(), p=2, dim=1).to(device)
    train_labels = feature_pack["train_labels"].long().to(device)

    seen_classes = [int(c) for c in feature_pack["seen_classes"]]
    class_to_local = {class_id: idx for idx, class_id in enumerate(seen_classes)}
    local_labels = torch.tensor([class_to_local[int(label)] for label in train_labels.tolist()], device=device)
    one_hot = F.one_hot(local_labels, num_classes=len(seen_classes)).float()

    seen_attributes = attributes[seen_classes]
    xtx = train_features.T @ train_features
    sts = seen_attributes.T @ seen_attributes
    eye_x = torch.eye(xtx.size(0), device=device, dtype=train_features.dtype)
    eye_s = torch.eye(sts.size(0), device=device, dtype=train_features.dtype)

    left = torch.linalg.solve(
        xtx + regularization * eye_x,
        train_features.T @ one_hot @ seen_attributes,
    )
    compatibility = torch.linalg.solve(
        sts + semantic_regularization * eye_s,
        left.T,
    ).T

    logits = test_features @ compatibility @ attributes.T
    logits = _calibrate_logits(logits, seen_classes, calibration_gamma)
    preds = logits.argmax(dim=1)
    seen_acc, unseen_acc, harmonic = evaluate_predictions(
        preds,
        feature_pack["test_labels"].to(device),
        seen_classes,
        feature_pack["unseen_classes"],
    )
    print(
        f"[{log_prefix}] Results: S={seen_acc * 100:.2f}% | "
        f"U={unseen_acc * 100:.2f}% | H={harmonic * 100:.2f}%"
    )
    return {
        "seen_acc": seen_acc,
        "unseen_acc": unseen_acc,
        "harmonic": harmonic,
    }


def sae_baseline(
    feature_pack,
    regularization=1e-3,
    calibration_gamma=0.0,
    device="cuda",
    log_prefix="SAE-style",
):
    """Structured-embedding style linear semantic projection baseline."""
    train_features = F.normalize(feature_pack["train_features"].float(), p=2, dim=1).to(device)
    test_features = F.normalize(feature_pack["test_features"].float(), p=2, dim=1).to(device)
    attributes = F.normalize(feature_pack["attributes"].float(), p=2, dim=1).to(device)
    train_labels = feature_pack["train_labels"].long().to(device)

    targets = attributes[train_labels]
    xtx = train_features.T @ train_features
    eye = torch.eye(xtx.size(0), device=device, dtype=train_features.dtype)
    projection = torch.linalg.solve(xtx + regularization * eye, train_features.T @ targets)

    projected_test = F.normalize(test_features @ projection, p=2, dim=1)
    logits = projected_test @ attributes.T
    logits = _calibrate_logits(logits, feature_pack["seen_classes"], calibration_gamma)
    preds = logits.argmax(dim=1)
    seen_acc, unseen_acc, harmonic = evaluate_predictions(
        preds,
        feature_pack["test_labels"].to(device),
        feature_pack["seen_classes"],
        feature_pack["unseen_classes"],
    )
    print(
        f"[{log_prefix}] Results: S={seen_acc * 100:.2f}% | "
        f"U={unseen_acc * 100:.2f}% | H={harmonic * 100:.2f}%"
    )
    return {
        "seen_acc": seen_acc,
        "unseen_acc": unseen_acc,
        "harmonic": harmonic,
    }


def f_clswgan_baseline(
    feature_pack,
    semantic_dim,
    visual_dim,
    noise_dim=15,
    batch_size=64,
    epochs=100,
    lr=0.0001,
    lambda_gp=10.0,
    critic_steps=5,
    hidden_dim=1024,
    fake_seen_per_class=50,
    fake_unseen_per_class=1000,
    classifier_epochs=50,
    calibration_gamma=0.0,
    device="cuda",
):
    """f-CLSWGAN-style baseline: WGAN-GP feature generator without Lsp/Lcon."""
    return train_spcgan(
        feature_pack["train_features"],
        feature_pack["train_labels"],
        feature_pack["attributes"],
        feature_pack["seen_classes"],
        feature_pack["unseen_classes"],
        feature_pack["test_features"],
        feature_pack["test_labels"],
        semantic_dim,
        visual_dim,
        noise_dim=noise_dim,
        batch_size=batch_size,
        epochs=epochs,
        lr=lr,
        lambda_gp=lambda_gp,
        use_structural_loss=False,
        use_contrastive_loss=False,
        critic_steps=critic_steps,
        hidden_dim=hidden_dim,
        fake_seen_per_class=fake_seen_per_class,
        fake_unseen_per_class=fake_unseen_per_class,
        classifier_epochs=classifier_epochs,
        calibration_gamma=calibration_gamma,
        device=device,
        log_prefix="f-CLSWGAN-style",
    )[2]


class Encoder(nn.Module):
    def __init__(self, input_dim, hidden_dim, latent_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.LeakyReLU(0.2, True),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LeakyReLU(0.2, True),
        )
        self.mu = nn.Linear(hidden_dim, latent_dim)
        self.logvar = nn.Linear(hidden_dim, latent_dim)

    def forward(self, x):
        h = self.net(x)
        return self.mu(h), self.logvar(h).clamp(-8.0, 8.0)


class Decoder(nn.Module):
    def __init__(self, latent_dim, hidden_dim, output_dim, normalize_output=False):
        super().__init__()
        self.normalize_output = normalize_output
        self.net = nn.Sequential(
            nn.Linear(latent_dim, hidden_dim),
            nn.LeakyReLU(0.2, True),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LeakyReLU(0.2, True),
            nn.Linear(hidden_dim, output_dim),
        )

    def forward(self, z):
        out = self.net(z)
        if self.normalize_output:
            out = F.normalize(out, p=2, dim=1)
        return out


class ConditionalDecoder(nn.Module):
    def __init__(self, latent_dim, semantic_dim, hidden_dim, output_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(latent_dim + semantic_dim, hidden_dim),
            nn.LeakyReLU(0.2, True),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LeakyReLU(0.2, True),
            nn.Linear(hidden_dim, output_dim),
        )

    def forward(self, z, semantics):
        out = self.net(torch.cat([z, semantics], dim=1))
        return F.normalize(out, p=2, dim=1)


class AlignedVAE(nn.Module):
    def __init__(self, visual_dim, semantic_dim, hidden_dim=1024, latent_dim=128):
        super().__init__()
        self.visual_encoder = Encoder(visual_dim, hidden_dim, latent_dim)
        self.semantic_encoder = Encoder(semantic_dim, hidden_dim, latent_dim)
        self.visual_decoder = Decoder(
            latent_dim, hidden_dim, visual_dim, normalize_output=True
        )
        self.semantic_decoder = Decoder(latent_dim, hidden_dim, semantic_dim)

    @staticmethod
    def reparameterize(mu, logvar):
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std


def _kl_divergence(mu, logvar):
    return -0.5 * torch.mean(1 + logvar - mu.pow(2) - logvar.exp())


def train_cada_vae_baseline(
    feature_pack,
    semantic_dim,
    visual_dim,
    batch_size=128,
    epochs=100,
    lr=0.0001,
    hidden_dim=1024,
    latent_dim=128,
    beta_kl=0.01,
    beta_align=1.0,
    beta_cross=0.25,
    fake_seen_per_class=50,
    fake_unseen_per_class=1000,
    classifier_epochs=50,
    calibration_gamma=0.0,
    device="cuda",
):
    """CADA-VAE-style baseline trained only on seen visual-semantic pairs."""
    dataset = FeatureDataset(
        feature_pack["train_features"], feature_pack["train_labels"], feature_pack["attributes"]
    )
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True, drop_last=True)
    if len(dataloader) == 0:
        raise ValueError("Training set is smaller than batch size.")

    model = AlignedVAE(
        visual_dim=visual_dim,
        semantic_dim=semantic_dim,
        hidden_dim=hidden_dim,
        latent_dim=latent_dim,
    ).to(device)
    optimizer = optim.Adam(model.parameters(), lr=lr)

    print(
        f"[CADA-VAE-style] Start training: epochs={epochs}, batch={batch_size}, "
        f"latent_dim={latent_dim}, fake_seen/class={fake_seen_per_class}, "
        f"fake_unseen/class={fake_unseen_per_class}, calibration_gamma={calibration_gamma}"
    )

    last_loss = 0.0
    for epoch in range(epochs):
        for real_feats, _labels, semantics in dataloader:
            real_feats = real_feats.to(device)
            semantics = semantics.to(device)

            vx_mu, vx_logvar = model.visual_encoder(real_feats)
            se_mu, se_logvar = model.semantic_encoder(semantics)
            z_v = model.reparameterize(vx_mu, vx_logvar)
            z_s = model.reparameterize(se_mu, se_logvar)

            recon_x = model.visual_decoder(z_v)
            recon_s = model.semantic_decoder(z_s)
            cross_x = model.visual_decoder(z_s)
            cross_s = model.semantic_decoder(z_v)

            recon_loss = F.mse_loss(recon_x, real_feats) + F.mse_loss(recon_s, semantics)
            cross_loss = F.mse_loss(cross_x, real_feats) + F.mse_loss(cross_s, semantics)
            align_loss = F.mse_loss(vx_mu, se_mu) + F.mse_loss(vx_logvar, se_logvar)
            kl_loss = _kl_divergence(vx_mu, vx_logvar) + _kl_divergence(se_mu, se_logvar)
            loss = recon_loss + beta_cross * cross_loss + beta_align * align_loss + beta_kl * kl_loss

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            last_loss = loss.item()

        print(f"[CADA-VAE-style] Epoch {epoch + 1:03d}/{epochs} | Loss {last_loss:.4f}")

    print("[CADA-VAE-style] Training finished. Generating pseudo features.")
    fake_seen_feats, fake_seen_labels = generate_cada_vae_features(
        model,
        feature_pack["seen_classes"],
        feature_pack["attributes"],
        fake_seen_per_class,
        device,
    )
    fake_unseen_feats, fake_unseen_labels = generate_cada_vae_features(
        model,
        feature_pack["unseen_classes"],
        feature_pack["attributes"],
        fake_unseen_per_class,
        device,
    )

    all_train_feats = torch.cat(
        [feature_pack["train_features"].to(device), fake_seen_feats, fake_unseen_feats], dim=0
    )
    all_train_labels = torch.cat(
        [feature_pack["train_labels"].to(device), fake_seen_labels, fake_unseen_labels], dim=0
    )
    classifier = train_classifier(
        all_train_feats,
        all_train_labels,
        feature_pack["attributes"].size(0),
        epochs=classifier_epochs,
        device=device,
    )
    seen_acc, unseen_acc, harmonic = evaluate_classifier(
        classifier,
        feature_pack["test_features"],
        feature_pack["test_labels"],
        feature_pack["seen_classes"],
        feature_pack["unseen_classes"],
        device,
        calibration_gamma=calibration_gamma,
    )
    print(
        f"[CADA-VAE-style] Results: S={seen_acc * 100:.2f}% | "
        f"U={unseen_acc * 100:.2f}% | H={harmonic * 100:.2f}%"
    )
    return {
        "seen_acc": seen_acc,
        "unseen_acc": unseen_acc,
        "harmonic": harmonic,
        "loss": last_loss,
    }


def generate_cada_vae_features(model, classes, attributes, n_samples_per_class, device):
    if n_samples_per_class <= 0:
        visual_dim = model.visual_decoder.net[-1].out_features
        return (
            torch.empty(0, visual_dim, device=device),
            torch.empty(0, dtype=torch.long, device=device),
        )

    model.eval()
    feats = []
    labels = []
    with torch.no_grad():
        for class_id in classes:
            semantics = attributes[class_id].unsqueeze(0).repeat(n_samples_per_class, 1).to(device)
            mu, logvar = model.semantic_encoder(semantics)
            z = model.reparameterize(mu, logvar)
            fake = model.visual_decoder(z)
            feats.append(fake)
            labels.extend([int(class_id)] * n_samples_per_class)
    return torch.cat(feats, dim=0), torch.tensor(labels, dtype=torch.long, device=device)


def train_tf_vaegan_baseline(
    feature_pack,
    semantic_dim,
    visual_dim,
    batch_size=128,
    epochs=100,
    lr=0.0001,
    lambda_gp=10.0,
    hidden_dim=1024,
    latent_dim=128,
    critic_steps=5,
    beta_kl=0.01,
    recon_weight=10.0,
    adv_weight=1.0,
    cls_weight=0.1,
    aux_classifier_epochs=25,
    fake_seen_per_class=50,
    fake_unseen_per_class=1000,
    classifier_epochs=50,
    calibration_gamma=0.0,
    log_interval=20,
    device="cuda",
):
    """
    TF-VAEGAN-style baseline: conditional VAE feature generator with a WGAN-GP
    discriminator. It is a local feature-level style baseline, not a claim of
    exact reproduction of the original TF-VAEGAN implementation.
    """
    dataset = FeatureDataset(
        feature_pack["train_features"], feature_pack["train_labels"], feature_pack["attributes"]
    )
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True, drop_last=True)
    if len(dataloader) == 0:
        raise ValueError("Training set is smaller than batch size.")

    encoder = Encoder(visual_dim + semantic_dim, hidden_dim, latent_dim).to(device)
    decoder = ConditionalDecoder(latent_dim, semantic_dim, hidden_dim, visual_dim).to(device)
    discriminator = Discriminator(semantic_dim, visual_dim, hidden_dim=hidden_dim).to(device)

    optimizer_eg = optim.Adam(
        list(encoder.parameters()) + list(decoder.parameters()),
        lr=lr,
        betas=(0.5, 0.999),
    )
    optimizer_d = optim.Adam(discriminator.parameters(), lr=lr, betas=(0.5, 0.999))

    aux_classifier = None
    if cls_weight > 0:
        print(
            f"[TF-VAEGAN-style] Training seen auxiliary classifier: "
            f"epochs={aux_classifier_epochs}"
        )
        aux_classifier = train_classifier(
            feature_pack["train_features"].to(device),
            feature_pack["train_labels"].to(device),
            feature_pack["attributes"].size(0),
            epochs=aux_classifier_epochs,
            device=device,
        )
        aux_classifier.eval()
        for param in aux_classifier.parameters():
            param.requires_grad_(False)

    print(
        f"[TF-VAEGAN-style] Start training: epochs={epochs}, batch={batch_size}, "
        f"latent_dim={latent_dim}, critic_steps={critic_steps}, "
        f"recon_weight={recon_weight}, beta_kl={beta_kl}, adv_weight={adv_weight}, "
        f"cls_weight={cls_weight}, fake_seen/class={fake_seen_per_class}, "
        f"fake_unseen/class={fake_unseen_per_class}, calibration_gamma={calibration_gamma}"
    )

    last_metrics = {
        "d_loss": 0.0,
        "eg_loss": 0.0,
        "recon": 0.0,
        "kl": 0.0,
        "adv": 0.0,
        "cls": 0.0,
    }

    for epoch in range(epochs):
        for real_feats, labels, semantics in dataloader:
            real_feats = real_feats.to(device)
            labels = labels.to(device)
            semantics = semantics.to(device)
            current_batch = real_feats.size(0)

            for _ in range(critic_steps):
                optimizer_d.zero_grad()
                z = torch.randn(current_batch, latent_dim, device=device)
                with torch.no_grad():
                    fake_feats = decoder(z, semantics)
                d_real = discriminator(real_feats, semantics).mean()
                d_fake = discriminator(fake_feats, semantics).mean()
                gp = calc_gradient_penalty(
                    discriminator,
                    real_feats,
                    fake_feats,
                    semantics,
                    lambda_gp=lambda_gp,
                    device=device,
                )
                d_loss = d_fake - d_real + gp
                d_loss.backward()
                optimizer_d.step()

            optimizer_eg.zero_grad()
            mu, logvar = encoder(torch.cat([real_feats, semantics], dim=1))
            std = torch.exp(0.5 * logvar)
            z_enc = mu + torch.randn_like(std) * std
            recon_feats = decoder(z_enc, semantics)

            z_rand = torch.randn(current_batch, latent_dim, device=device)
            fake_feats = decoder(z_rand, semantics)

            recon_loss = F.mse_loss(recon_feats, real_feats)
            kl_loss = _kl_divergence(mu, logvar)
            adv_loss = -0.5 * (
                discriminator(recon_feats, semantics).mean()
                + discriminator(fake_feats, semantics).mean()
            )
            cls_loss = torch.zeros((), device=device)
            if aux_classifier is not None:
                cls_loss = 0.5 * (
                    F.cross_entropy(aux_classifier(recon_feats), labels)
                    + F.cross_entropy(aux_classifier(fake_feats), labels)
                )

            eg_loss = (
                recon_weight * recon_loss
                + beta_kl * kl_loss
                + adv_weight * adv_loss
                + cls_weight * cls_loss
            )
            eg_loss.backward()
            optimizer_eg.step()

            last_metrics = {
                "d_loss": d_loss.item(),
                "eg_loss": eg_loss.item(),
                "recon": recon_loss.item(),
                "kl": kl_loss.item(),
                "adv": adv_loss.item(),
                "cls": cls_loss.item(),
            }

        if log_interval <= 0:
            should_log = epoch == 0 or epoch + 1 == epochs
        else:
            should_log = epoch == 0 or (epoch + 1) % log_interval == 0 or epoch + 1 == epochs
        if should_log:
            print(
                f"[TF-VAEGAN-style] Epoch {epoch + 1:03d}/{epochs} | "
                f"D {last_metrics['d_loss']:.4f} | EG {last_metrics['eg_loss']:.4f} "
                f"(Recon {last_metrics['recon']:.4f}, KL {last_metrics['kl']:.4f}, "
                f"Adv {last_metrics['adv']:.4f}, Cls {last_metrics['cls']:.4f})"
            )

    print("[TF-VAEGAN-style] Training finished. Generating pseudo features.")
    fake_seen_feats, fake_seen_labels = generate_tf_vaegan_features(
        decoder,
        feature_pack["seen_classes"],
        feature_pack["attributes"],
        latent_dim,
        fake_seen_per_class,
        device,
    )
    fake_unseen_feats, fake_unseen_labels = generate_tf_vaegan_features(
        decoder,
        feature_pack["unseen_classes"],
        feature_pack["attributes"],
        latent_dim,
        fake_unseen_per_class,
        device,
    )

    all_train_feats = torch.cat(
        [feature_pack["train_features"].to(device), fake_seen_feats, fake_unseen_feats], dim=0
    )
    all_train_labels = torch.cat(
        [feature_pack["train_labels"].to(device), fake_seen_labels, fake_unseen_labels], dim=0
    )
    classifier = train_classifier(
        all_train_feats,
        all_train_labels,
        feature_pack["attributes"].size(0),
        epochs=classifier_epochs,
        device=device,
    )
    seen_acc, unseen_acc, harmonic = evaluate_classifier(
        classifier,
        feature_pack["test_features"],
        feature_pack["test_labels"],
        feature_pack["seen_classes"],
        feature_pack["unseen_classes"],
        device,
        calibration_gamma=calibration_gamma,
    )
    print(
        f"[TF-VAEGAN-style] Results: S={seen_acc * 100:.2f}% | "
        f"U={unseen_acc * 100:.2f}% | H={harmonic * 100:.2f}%"
    )
    return {
        "seen_acc": seen_acc,
        "unseen_acc": unseen_acc,
        "harmonic": harmonic,
        **last_metrics,
    }


def generate_tf_vaegan_features(
    decoder,
    classes,
    attributes,
    latent_dim,
    n_samples_per_class,
    device,
):
    if n_samples_per_class <= 0:
        visual_dim = decoder.net[-1].out_features
        return (
            torch.empty(0, visual_dim, device=device),
            torch.empty(0, dtype=torch.long, device=device),
        )

    decoder.eval()
    feats = []
    labels = []
    with torch.no_grad():
        for class_id in classes:
            semantics = attributes[class_id].unsqueeze(0).repeat(n_samples_per_class, 1).to(device)
            z = torch.randn(n_samples_per_class, latent_dim, device=device)
            fake = decoder(z, semantics)
            feats.append(fake)
            labels.extend([int(class_id)] * n_samples_per_class)
    return torch.cat(feats, dim=0), torch.tensor(labels, dtype=torch.long, device=device)
