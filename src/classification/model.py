import torch
import torch.nn as nn
from torchvision import models

SUPPORTED_MODELS = [
    "resnet18", "resnet50", "densenet121", "efficientnet_b0",
    "mobilenet_v3_large", "vit_b_16", "swin_v2_t"
]
BUILDERS = {
    "resnet18": (models.resnet18, models.ResNet18_Weights.DEFAULT),
    "resnet50": (models.resnet50, models.ResNet50_Weights.DEFAULT),
    "densenet121": (models.densenet121, models.DenseNet121_Weights.DEFAULT),
    "efficientnet_b0": (models.efficientnet_b0, models.EfficientNet_B0_Weights.DEFAULT),
    "mobilenet_v3_large": (models.mobilenet_v3_large, models.MobileNet_V3_Large_Weights.DEFAULT),
    "vit_b_16": (models.vit_b_16, models.ViT_B_16_Weights.DEFAULT),
    "swin_v2_t": (models.swin_v2_t, models.Swin_V2_T_Weights.DEFAULT),
}

def get_device():
    if torch.cuda.is_available():
        device = torch.device("cuda")
        print("GPU:", torch.cuda.get_device_name(0))
        return device
    print("CUDA unavailable; using CPU")
    return torch.device("cpu")

def adapt_first_conv_to_grayscale(model):
    for name, layer in model.named_modules():
        if isinstance(layer, nn.Conv2d) and layer.in_channels == 3:
            parent_name, _, child_name = name.rpartition(".")
            parent = model.get_submodule(parent_name) if parent_name else model
            new_layer = nn.Conv2d(
                1, layer.out_channels, layer.kernel_size, layer.stride,
                layer.padding, layer.dilation, 1, layer.bias is not None,
                layer.padding_mode
            )
            with torch.no_grad():
                new_layer.weight.copy_(layer.weight.mean(dim=1, keepdim=True))
                if layer.bias is not None:
                    new_layer.bias.copy_(layer.bias)
            parent._modules[child_name] = new_layer
            return model
    raise RuntimeError("Could not locate a 3-channel convolution.")

def build_model(model_name="resnet18", pretrained=True, num_classes=4, in_channels=1):
    name = model_name.lower()
    if name not in BUILDERS:
        raise ValueError(f"Choose one of: {SUPPORTED_MODELS}")
    if in_channels not in (1, 3):
        raise ValueError("in_channels must be 1 or 3")
    constructor, weights_enum = BUILDERS[name]
    model = constructor(weights=weights_enum if pretrained else None)
    if in_channels == 1:
        model = adapt_first_conv_to_grayscale(model)
    if name.startswith("resnet"):
        model.fc = nn.Linear(model.fc.in_features, num_classes)
    elif name == "densenet121":
        model.classifier = nn.Linear(model.classifier.in_features, num_classes)
    elif name in ("efficientnet_b0", "mobilenet_v3_large"):
        old = model.classifier[-1]
        model.classifier[-1] = nn.Linear(old.in_features, num_classes)
    elif name == "vit_b_16":
        old = model.heads.head
        model.heads.head = nn.Linear(old.in_features, num_classes)
    elif name == "swin_v2_t":
        old = model.head
        model.head = nn.Linear(old.in_features, num_classes)
    return model
