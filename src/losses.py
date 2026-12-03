import torch
import torch.nn.functional as F


def calc_gradient_penalty(netD, real_data, fake_data, semantics, lambda_gp=10.0, device="cuda"):
    alpha = torch.rand(real_data.size(0), 1, device=device)
    alpha = alpha.expand_as(real_data)

    interpolates = alpha * real_data + ((1 - alpha) * fake_data)
    interpolates = interpolates.requires_grad_(True)

    disc_interpolates = netD(interpolates, semantics)

    gradients = torch.autograd.grad(
        outputs=disc_interpolates,
        inputs=interpolates,
        grad_outputs=torch.ones_like(disc_interpolates, device=device),
        create_graph=True,
        retain_graph=True,
        only_inputs=True,
    )[0]

    gradient_penalty = ((gradients.norm(2, dim=1) - 1) ** 2).mean() * lambda_gp
    return gradient_penalty


def calc_structural_preservation_loss(semantics_matrix, fake_features_matrix):
    """
    Structural preservation loss.

    It aligns the semantic similarity matrix with the generated visual-feature
    similarity matrix inside the current batch.
    """
    norm_semantics = F.normalize(semantics_matrix, p=2, dim=1)
    semantic_similarity = torch.matmul(norm_semantics, norm_semantics.T)

    norm_fake = F.normalize(fake_features_matrix, p=2, dim=1)
    visual_similarity = torch.matmul(norm_fake, norm_fake.T)

    return F.mse_loss(semantic_similarity, visual_similarity)


def calc_contrastive_loss(fake_features, real_features, labels, temperature=0.1):
    """
    InfoNCE-style contrastive loss.

    Generated features are anchors; real features from the same class are
    positives, and real features from other classes in the batch are negatives.
    """
    fake_features = F.normalize(fake_features, p=2, dim=1)
    real_features = F.normalize(real_features, p=2, dim=1)

    similarity_matrix = torch.matmul(fake_features, real_features.T) / temperature

    labels = labels.contiguous().view(-1, 1)
    mask = torch.eq(labels, labels.T).float()

    sim_max, _ = torch.max(similarity_matrix, dim=1, keepdim=True)
    logits = similarity_matrix - sim_max.detach()

    exp_logits = torch.exp(logits)
    log_prob = logits - torch.log(exp_logits.sum(dim=1, keepdim=True))

    mean_log_prob_pos = (mask * log_prob).sum(1) / mask.sum(1).clamp_min(1.0)
    return -mean_log_prob_pos.mean()


def calc_prototype_alignment_loss(fake_features, semantic_prototypes):
    """
    Align generated visual features with their CLIP text prototypes.

    The offline visual and semantic features live in the same CLIP space in this
    project, so cosine distance is the most direct distillation signal.
    """
    fake_features = F.normalize(fake_features, p=2, dim=1)
    semantic_prototypes = F.normalize(semantic_prototypes, p=2, dim=1)
    return 1.0 - F.cosine_similarity(fake_features, semantic_prototypes, dim=1).mean()


def calc_prototype_classification_loss(
    fake_features,
    labels,
    semantic_prototypes,
    temperature=0.07,
):
    """
    Classify generated features with frozen CLIP text prototypes.

    This makes generated visual features discriminative in the shared CLIP space,
    instead of only close to their paired text vector.
    """
    if temperature <= 0:
        raise ValueError("temperature must be positive.")
    fake_features = F.normalize(fake_features, p=2, dim=1)
    semantic_prototypes = F.normalize(semantic_prototypes, p=2, dim=1)
    logits = fake_features.matmul(semantic_prototypes.T) / temperature
    return F.cross_entropy(logits, labels)


def calc_class_center_alignment_loss(fake_features, labels, class_centers):
    """
    Pull generated seen features toward frozen seen-class visual centers.

    The centers are computed only from GAN training features, so this preserves
    the no-unseen-leakage protocol.
    """
    fake_features = F.normalize(fake_features, p=2, dim=1)
    target_centers = F.normalize(class_centers[labels], p=2, dim=1)
    return 1.0 - F.cosine_similarity(fake_features, target_centers, dim=1).mean()
