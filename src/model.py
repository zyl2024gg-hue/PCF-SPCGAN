import torch
import torch.nn as nn
import torch.nn.functional as F

class Generator(nn.Module):
    def __init__(self, semantic_dim, noise_dim, visual_dim, hidden_dim=4096):
        super(Generator, self).__init__()
        self.net = nn.Sequential(
            nn.Linear(semantic_dim + noise_dim, hidden_dim),
            nn.LeakyReLU(0.2, True),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LeakyReLU(0.2, True),
            nn.Linear(hidden_dim, visual_dim),
        )

    def forward(self, noise, semantics):
        x = torch.cat([noise, semantics], dim=1)
        return F.normalize(self.net(x), p=2, dim=1)

class Discriminator(nn.Module):
    def __init__(self, semantic_dim, visual_dim, hidden_dim=4096):
        super(Discriminator, self).__init__()
        self.net = nn.Sequential(
            nn.Linear(visual_dim + semantic_dim, hidden_dim),
            nn.LeakyReLU(0.2, True),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LeakyReLU(0.2, True),
            nn.Linear(hidden_dim, 1)
        )

    def forward(self, visual_feature, semantics):
        x = torch.cat([visual_feature, semantics], dim=1)
        return self.net(x)
