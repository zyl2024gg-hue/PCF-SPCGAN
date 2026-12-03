import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F

class SimpleClassifier(nn.Module):
    def __init__(self, input_dim, num_classes):
        super(SimpleClassifier, self).__init__()
        self.fc = nn.Linear(input_dim, num_classes)

    def forward(self, x):
        return self.fc(x)

def train_classifier(features, labels, num_classes, epochs=30, batch_size=64, lr=0.001, device='cuda'):
    dataset = torch.utils.data.TensorDataset(features, labels)
    dataloader = torch.utils.data.DataLoader(dataset, batch_size=batch_size, shuffle=True)
    
    classifier = SimpleClassifier(features.size(1), num_classes).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(classifier.parameters(), lr=lr)
    
    classifier.train()
    for epoch in range(epochs):
        for batch_features, batch_labels in dataloader:
            batch_features = batch_features.to(device)
            batch_labels = batch_labels.to(device)
            
            optimizer.zero_grad()
            outputs = classifier(batch_features)
            loss = criterion(outputs, batch_labels)
            loss.backward()
            optimizer.step()
            
    return classifier

def evaluate_classifier(
    classifier,
    test_features,
    test_labels,
    seen_classes,
    unseen_classes,
    device='cuda',
    calibration_gamma=0.0,
    prototype_attributes=None,
    prototype_fusion_weight=0.0,
    prototype_temperature=0.07,
    calibrate_prototype_scores=True,
):
    classifier.eval()
    with torch.no_grad():
        test_features = test_features.to(device)
        test_labels = test_labels.to(device)
        outputs = classifier(test_features)

        if calibration_gamma != 0:
            calibrated_outputs = outputs.clone()
            seen_indices = torch.tensor(list(seen_classes), device=device, dtype=torch.long)
            calibrated_outputs[:, seen_indices] -= calibration_gamma
            outputs = calibrated_outputs

        if prototype_attributes is not None and prototype_fusion_weight > 0:
            if not 0 <= prototype_fusion_weight <= 1:
                raise ValueError("prototype_fusion_weight must be in [0, 1].")
            if prototype_temperature <= 0:
                raise ValueError("prototype_temperature must be positive.")
            prototype_attributes = prototype_attributes.to(device)
            proto_logits = torch.matmul(
                F.normalize(test_features, p=2, dim=1),
                F.normalize(prototype_attributes, p=2, dim=1).T,
            ) / prototype_temperature
            if calibrate_prototype_scores and calibration_gamma != 0:
                proto_logits = proto_logits.clone()
                seen_indices = torch.tensor(list(seen_classes), device=device, dtype=torch.long)
                proto_logits[:, seen_indices] -= calibration_gamma
            classifier_probs = F.softmax(outputs, dim=1)
            prototype_probs = F.softmax(proto_logits, dim=1)
            outputs = (
                (1.0 - prototype_fusion_weight) * classifier_probs
                + prototype_fusion_weight * prototype_probs
            )

        _, preds = torch.max(outputs, 1)
        
        # Calculate Seen Accuracy
        seen_mask = torch.tensor([label.item() in seen_classes for label in test_labels], device=device)
        seen_correct = (preds[seen_mask] == test_labels[seen_mask]).sum().item()
        seen_total = seen_mask.sum().item()
        acc_seen = seen_correct / seen_total if seen_total > 0 else 0
        
        # Calculate Unseen Accuracy
        unseen_mask = torch.tensor([label.item() in unseen_classes for label in test_labels], device=device)
        unseen_correct = (preds[unseen_mask] == test_labels[unseen_mask]).sum().item()
        unseen_total = unseen_mask.sum().item()
        acc_unseen = unseen_correct / unseen_total if unseen_total > 0 else 0
        
        # Calculate Harmonic Mean
        if acc_seen == 0 and acc_unseen == 0:
            H = 0
        else:
            H = 2 * acc_seen * acc_unseen / (acc_seen + acc_unseen)
            
    return acc_seen, acc_unseen, H
