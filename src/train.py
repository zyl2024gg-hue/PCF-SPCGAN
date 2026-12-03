import torch
import torch.optim as optim
from torch.utils.data import DataLoader

from .classifier import evaluate_classifier, train_classifier
from .dataset import FeatureDataset, generate_synthetic_data
from .losses import (
    calc_class_center_alignment_loss,
    calc_contrastive_loss,
    calc_gradient_penalty,
    calc_prototype_alignment_loss,
    calc_prototype_classification_loss,
    calc_structural_preservation_loss,
)
from .model import Discriminator, Generator


def train_spcgan(
    train_features,
    train_labels,
    attributes,
    seen_classes,
    unseen_classes,
    test_features,
    test_labels,
    semantic_dim,
    visual_dim,
    noise_dim=15,
    batch_size=64,
    epochs=100,
    lr=0.0001,
    lambda_gp=10.0,
    alpha=1.0,
    beta=1.0,
    prototype_weight=0.0,
    prototype_cls_weight=0.0,
    center_weight=0.0,
    use_structural_loss=True,
    use_contrastive_loss=True,
    use_prototype_loss=False,
    critic_steps=5,
    hidden_dim=4096,
    fake_seen_per_class=100,
    fake_unseen_per_class=500,
    classifier_epochs=30,
    classifier_lr=0.001,
    calibration_gamma=0.0,
    prototype_fusion_weight=0.0,
    prototype_temperature=0.07,
    log_interval=1,
    device="cuda",
    log_prefix="SPCGAN",
):
    dataset = FeatureDataset(train_features, train_labels, attributes)
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True, drop_last=True)

    if len(dataloader) == 0:
        raise ValueError(
            f"Training set has {len(dataset)} samples, smaller than batch_size={batch_size}."
        )

    netG = Generator(semantic_dim, noise_dim, visual_dim, hidden_dim=hidden_dim).to(device)
    netD = Discriminator(semantic_dim, visual_dim, hidden_dim=hidden_dim).to(device)

    optimizerG = optim.Adam(netG.parameters(), lr=lr, betas=(0.5, 0.999))
    optimizerD = optim.Adam(netD.parameters(), lr=lr, betas=(0.5, 0.999))

    print(
        f"[{log_prefix}] Start GAN training: epochs={epochs}, batch={batch_size}, "
        f"critic_steps={critic_steps}, Lsp={use_structural_loss}, Lcon={use_contrastive_loss}, "
        f"alpha={alpha}, beta={beta}, "
        f"Lproto={use_prototype_loss}, proto_weight={prototype_weight}, "
        f"proto_cls_weight={prototype_cls_weight}, center_weight={center_weight}, "
        f"fake_seen/class={fake_seen_per_class}, fake_unseen/class={fake_unseen_per_class}, "
        f"classifier_epochs={classifier_epochs}, classifier_lr={classifier_lr}, "
        f"calibration_gamma={calibration_gamma}, "
        f"prototype_fusion_weight={prototype_fusion_weight}, "
        f"prototype_temperature={prototype_temperature}"
    )

    last_metrics = {
        "d_loss": 0.0,
        "g_loss": 0.0,
        "wgan": 0.0,
        "sp": 0.0,
        "con": 0.0,
        "proto": 0.0,
        "proto_cls": 0.0,
        "center": 0.0,
    }

    class_centers = None
    if center_weight > 0:
        num_classes = attributes.size(0)
        class_centers = torch.zeros(num_classes, visual_dim, dtype=torch.float32)
        for class_id in seen_classes:
            mask = train_labels == int(class_id)
            if mask.any():
                class_centers[int(class_id)] = train_features[mask].float().mean(dim=0)
        class_centers = torch.nn.functional.normalize(class_centers, p=2, dim=1).to(device)

    for epoch in range(epochs):
        for real_feats, labels, semantics in dataloader:
            current_batch = real_feats.size(0)
            real_feats = real_feats.to(device)
            labels = labels.to(device)
            semantics = semantics.to(device)

            for _ in range(critic_steps):
                optimizerD.zero_grad()

                noise = torch.randn(current_batch, noise_dim, device=device)
                fake_feats = netG(noise, semantics)

                d_real = netD(real_feats, semantics).mean()
                d_fake = netD(fake_feats.detach(), semantics).mean()
                gp = calc_gradient_penalty(
                    netD,
                    real_feats,
                    fake_feats.detach(),
                    semantics,
                    lambda_gp,
                    device,
                )

                d_loss = d_fake - d_real + gp
                d_loss.backward()
                optimizerD.step()

            optimizerG.zero_grad()

            noise = torch.randn(current_batch, noise_dim, device=device)
            fake_feats = netG(noise, semantics)

            g_loss_wgan = -netD(fake_feats, semantics).mean()
            loss_sp = (
                calc_structural_preservation_loss(semantics, fake_feats)
                if use_structural_loss
                else torch.zeros((), device=device)
            )
            loss_con = (
                calc_contrastive_loss(fake_feats, real_feats, labels)
                if use_contrastive_loss
                else torch.zeros((), device=device)
            )
            loss_proto = (
                calc_prototype_alignment_loss(fake_feats, semantics)
                if use_prototype_loss
                else torch.zeros((), device=device)
            )
            loss_proto_cls = (
                calc_prototype_classification_loss(
                    fake_feats,
                    labels,
                    attributes.to(device),
                    temperature=prototype_temperature,
                )
                if prototype_cls_weight > 0
                else torch.zeros((), device=device)
            )
            loss_center = (
                calc_class_center_alignment_loss(fake_feats, labels, class_centers)
                if center_weight > 0
                else torch.zeros((), device=device)
            )

            g_loss = (
                g_loss_wgan
                + alpha * loss_sp
                + beta * loss_con
                + prototype_weight * loss_proto
                + prototype_cls_weight * loss_proto_cls
                + center_weight * loss_center
            )
            g_loss.backward()
            optimizerG.step()

            last_metrics = {
                "d_loss": d_loss.item(),
                "g_loss": g_loss.item(),
                "wgan": g_loss_wgan.item(),
                "sp": loss_sp.item(),
                "con": loss_con.item(),
                "proto": loss_proto.item(),
                "proto_cls": loss_proto_cls.item(),
                "center": loss_center.item(),
            }

        if log_interval <= 0:
            should_log = epoch == 0 or epoch + 1 == epochs
        else:
            should_log = epoch == 0 or (epoch + 1) % log_interval == 0 or epoch + 1 == epochs
        if should_log:
            print(
                f"[{log_prefix}] Epoch {epoch + 1:03d}/{epochs} | "
                f"D {last_metrics['d_loss']:.4f} | G {last_metrics['g_loss']:.4f} "
                f"(WGAN {last_metrics['wgan']:.4f}, SP {last_metrics['sp']:.4f}, "
                f"Con {last_metrics['con']:.4f}, Proto {last_metrics['proto']:.4f}, "
                f"ProtoCls {last_metrics['proto_cls']:.4f}, Center {last_metrics['center']:.4f})"
            )

    print(f"[{log_prefix}] GAN finished. Generating pseudo features.")

    fake_seen_feats, fake_seen_labels = generate_synthetic_data(
        netG,
        seen_classes,
        attributes,
        fake_seen_per_class,
        noise_dim,
        device,
    )
    fake_unseen_feats, fake_unseen_labels = generate_synthetic_data(
        netG,
        unseen_classes,
        attributes,
        fake_unseen_per_class,
        noise_dim,
        device,
    )

    all_train_feats = torch.cat(
        [train_features.to(device), fake_seen_feats, fake_unseen_feats], dim=0
    )
    all_train_labels = torch.cat(
        [train_labels.to(device), fake_seen_labels, fake_unseen_labels], dim=0
    )

    num_classes = attributes.size(0)
    classifier = train_classifier(
        all_train_feats,
        all_train_labels,
        num_classes,
        epochs=classifier_epochs,
        lr=classifier_lr,
        device=device,
    )

    acc_seen, acc_unseen, harmonic = evaluate_classifier(
        classifier,
        test_features,
        test_labels,
        seen_classes,
        unseen_classes,
        device,
        calibration_gamma=calibration_gamma,
        prototype_attributes=attributes,
        prototype_fusion_weight=prototype_fusion_weight,
        prototype_temperature=prototype_temperature,
    )

    result = {
        "seen_acc": acc_seen,
        "unseen_acc": acc_unseen,
        "harmonic": harmonic,
        **last_metrics,
    }
    print(
        f"[{log_prefix}] Results: S={acc_seen * 100:.2f}% | "
        f"U={acc_unseen * 100:.2f}% | H={harmonic * 100:.2f}%"
    )

    return netG, classifier, result


def run_ablation_suite(
    feature_pack,
    semantic_dim,
    visual_dim,
    noise_dim=15,
    batch_size=64,
    epochs=100,
    device="cuda",
    hidden_dim=4096,
    critic_steps=5,
    alpha=1.0,
    beta=1.0,
    classifier_epochs=30,
    fake_seen_per_class=100,
    fake_unseen_per_class=500,
    calibration_gamma=0.0,
    use_prototype_loss=False,
    prototype_weight=0.0,
    prototype_cls_weight=0.0,
    center_weight=0.0,
    prototype_fusion_weight=0.0,
    prototype_temperature=0.07,
    log_interval=1,
    seed=None,
):
    train_features = feature_pack["train_features"]
    train_labels = feature_pack["train_labels"]
    default_attributes = feature_pack["attributes"]
    manual_attributes = feature_pack.get("manual_attributes")
    rsgpt_attributes = feature_pack.get("rsgpt_attributes")
    if rsgpt_attributes is None:
        rsgpt_attributes = default_attributes
    test_features = feature_pack["test_features"]
    test_labels = feature_pack["test_labels"]
    seen_classes = feature_pack["seen_classes"]
    unseen_classes = feature_pack["unseen_classes"]

    experiments = [
        {
            "id": "1 (Base)",
            "mode": "Train",
            "rsgpt_semantic": False,
            "wgan": True,
            "lcon": False,
            "lsp": False,
            "eval_calibration_gamma": 0.0,
            "eval_prototype_fusion_weight": 0.0,
        },
        {
            "id": "2 (+RSGPT)",
            "mode": "Train",
            "rsgpt_semantic": True,
            "wgan": True,
            "lcon": False,
            "lsp": False,
            "eval_calibration_gamma": 0.0,
            "eval_prototype_fusion_weight": 0.0,
        },
        {
            "id": "3 (+Lcon)",
            "mode": "Train",
            "rsgpt_semantic": True,
            "wgan": True,
            "lcon": True,
            "lsp": False,
            "eval_calibration_gamma": 0.0,
            "eval_prototype_fusion_weight": 0.0,
        },
        {
            "id": "4 (Full-train)",
            "mode": "Train",
            "rsgpt_semantic": True,
            "wgan": True,
            "lcon": True,
            "lsp": True,
            "eval_calibration_gamma": 0.0,
            "eval_prototype_fusion_weight": 0.0,
        },
    ]

    rows = []
    trained = {}
    full_model_bundle = None

    for exp in experiments:
        if seed is not None:
            torch.manual_seed(seed)
            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(seed)
        prefix = f"Ablation {exp['id']}"
        attributes = (
            rsgpt_attributes
            if exp["rsgpt_semantic"]
            else manual_attributes if manual_attributes is not None else default_attributes
        )
        _, classifier, result = train_spcgan(
            train_features,
            train_labels,
            attributes,
            seen_classes,
            unseen_classes,
            test_features,
            test_labels,
            semantic_dim,
            visual_dim,
            noise_dim=noise_dim,
            batch_size=batch_size,
            epochs=epochs,
            use_structural_loss=exp["lsp"],
            use_contrastive_loss=exp["lcon"],
            alpha=alpha,
            beta=beta,
            use_prototype_loss=use_prototype_loss,
            prototype_weight=prototype_weight,
            prototype_cls_weight=prototype_cls_weight,
            center_weight=center_weight,
            hidden_dim=hidden_dim,
            critic_steps=critic_steps,
            fake_seen_per_class=fake_seen_per_class,
            fake_unseen_per_class=fake_unseen_per_class,
            classifier_epochs=classifier_epochs,
            calibration_gamma=exp["eval_calibration_gamma"],
            prototype_fusion_weight=exp["eval_prototype_fusion_weight"],
            prototype_temperature=prototype_temperature,
            log_interval=log_interval,
            device=device,
            log_prefix=prefix,
        )
        row = {
            **exp,
            "S": result["seen_acc"] * 100,
            "U": result["unseen_acc"] * 100,
            "H": result["harmonic"] * 100,
        }
        rows.append(row)
        trained[exp["id"]] = result
        if exp["id"] == "4 (Full-train)":
            full_model_bundle = {
                "classifier": classifier,
                "attributes": attributes,
                "test_features": test_features,
                "test_labels": test_labels,
                "seen_classes": seen_classes,
                "unseen_classes": unseen_classes,
            }

    if full_model_bundle is not None:
        eval_experiments = [
            {
                "id": "5 (+Calib)",
                "mode": "Eval",
                "rsgpt_semantic": True,
                "wgan": True,
                "lcon": True,
                "lsp": True,
                "eval_calibration_gamma": calibration_gamma,
                "eval_prototype_fusion_weight": 0.0,
            },
            {
                "id": "6 (+Fusion)",
                "mode": "Eval",
                "rsgpt_semantic": True,
                "wgan": True,
                "lcon": True,
                "lsp": True,
                "eval_calibration_gamma": 0.0,
                "eval_prototype_fusion_weight": prototype_fusion_weight,
            },
            {
                "id": "7 (+Calib+Fusion)",
                "mode": "Eval",
                "rsgpt_semantic": True,
                "wgan": True,
                "lcon": True,
                "lsp": True,
                "eval_calibration_gamma": calibration_gamma,
                "eval_prototype_fusion_weight": prototype_fusion_weight,
            },
        ]

        for exp in eval_experiments:
            classifier = full_model_bundle["classifier"]
            attributes = full_model_bundle["attributes"]
            s_acc, u_acc, harmonic = evaluate_classifier(
                classifier,
                full_model_bundle["test_features"],
                full_model_bundle["test_labels"],
                full_model_bundle["seen_classes"],
                full_model_bundle["unseen_classes"],
                device,
                calibration_gamma=exp["eval_calibration_gamma"],
                prototype_attributes=attributes,
                prototype_fusion_weight=exp["eval_prototype_fusion_weight"],
                prototype_temperature=prototype_temperature,
            )
            rows.append(
                {
                    **exp,
                    "S": s_acc * 100,
                    "U": u_acc * 100,
                    "H": harmonic * 100,
                }
            )

    return rows, trained


def format_ablation_table(rows):
    headers = [
        "Experiment",
        "Mode",
        "RSGPT",
        "WGAN",
        "Lcon",
        "Lsp",
        "Calib",
        "Fusion",
        "S (%)",
        "U (%)",
        "H (%)",
    ]
    lines = [" | ".join(headers), " | ".join(["---"] * len(headers))]
    for row in rows:
        values = [
            row["id"],
            row.get("mode", "Train"),
            "Run" if row["rsgpt_semantic"] else "Manual",
            "Run" if row["wgan"] else "-",
            "Run" if row["lcon"] else "-",
            "Run" if row["lsp"] else "-",
            f"{row.get('eval_calibration_gamma', 0.0):.2f}"
            if row.get("eval_calibration_gamma", 0.0)
            else "-",
            f"{row.get('eval_prototype_fusion_weight', 0.0):.2f}"
            if row.get("eval_prototype_fusion_weight", 0.0)
            else "-",
            f"{row['S']:.2f}",
            f"{row['U']:.2f}",
            f"{row['H']:.2f}",
        ]
        lines.append(" | ".join(values))
    return "\n".join(lines)
