import torch
from torch import nn


class DataNormalization(nn.Module):
    def __init__(self, num_features, eps=1e-5, momentum=0.1):
        super().__init__()
        self.bn = nn.BatchNorm2d(num_features=num_features, 
                                eps=float(eps), 
                                momentum=float(momentum), 
                                affine=False, 
                                track_running_stats=True)

    def forward(self, x):
        return self.bn(x)


class FeatureLayer(nn.Module):
    def __init__(self):
        super().__init__()
        self.identity_layer = nn.Identity()

    def forward(self, x):
        return self.identity_layer(x)