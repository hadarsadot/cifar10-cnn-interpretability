"""Feature extraction and activation maximization for a pretrained AlexNet.

The idea behind activation maximization: freeze the network weights and run
gradient *ascent* on the input image instead. The image that emerges is the
input that drives a chosen neuron, channel, or class as hard as possible, which
is a direct window into what that unit has learned to respond to.
"""

import torch
import torch.nn as nn
from torchvision.models import AlexNet_Weights, alexnet
from torchvision.models.feature_extraction import create_feature_extractor

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


class FeatureExtractor(nn.Module):
    """Wraps AlexNet and returns activations at a chosen layer (before ReLU)."""

    layer_dict = {
        "conv1": "features.0",
        "conv2": "features.3",
        "conv3": "features.6",
        "conv4": "features.8",
        "conv5": "features.10",
        "fc6": "classifier.1",
        "fc7": "classifier.4",
        "fc8": "classifier.6",
    }

    def __init__(self, required_layer="conv1"):
        super().__init__()
        model = alexnet(weights=AlexNet_Weights.DEFAULT)
        for param in model.parameters():
            param.requires_grad = False  # freeze: we only optimize the input
        model.eval()
        self.required_layer = required_layer
        self.model = create_feature_extractor(
            model,
            return_nodes={FeatureExtractor.layer_dict[required_layer]: "activation"},
        )

    def forward(self, x):
        return self.model(x)["activation"]


def tv_color_normalization(im_tensor):
    """Normalize to ImageNet mean/std, as TorchVision pretrained models expect.

    Accepts (C, H, W) or (N, C, H, W).
    """
    mean = torch.tensor(IMAGENET_MEAN, device=im_tensor.device)
    std = torch.tensor(IMAGENET_STD, device=im_tensor.device)
    if im_tensor.dim() == 4:
        mean = mean.view(1, 3, 1, 1)
        std = std.view(1, 3, 1, 1)
    else:
        mean = mean.view(3, 1, 1)
        std = std.view(3, 1, 1)
    return (im_tensor - mean) / std


def gradient_ascent(model, init_image, objective_fn, n_steps=200, alpha=6.0):
    """Optimize init_image to maximize objective_fn(model_output).

    Args:
        model:        FeatureExtractor or a frozen classifier
        init_image:   Tensor (3, 224, 224), values in [0, 1]
        objective_fn: callable(out) -> scalar to MAXIMIZE
        n_steps:      number of gradient ascent iterations
        alpha:        step size

    Returns:
        Tensor (3, 224, 224), the optimized image with values in [0, 1].
    """
    device = next(model.parameters()).device
    img = init_image.clone().detach().to(device).requires_grad_(True)

    for _ in range(n_steps):
        normalized = tv_color_normalization(img.unsqueeze(0))  # (1, 3, H, W)
        out = model(normalized)
        loss = objective_fn(out)  # scalar to maximize
        model.zero_grad()
        loss.backward()
        with torch.no_grad():
            img = img + alpha * img.grad  # ascent step
            img = img.clamp(0, 1)         # keep pixels in range
        img = img.detach().requires_grad_(True)

    return img.detach().cpu()
