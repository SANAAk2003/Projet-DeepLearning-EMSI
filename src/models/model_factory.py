import torch
import torch.nn as nn
from torchvision import models

from src.config import ModelConfig


def get_model(config: ModelConfig) -> nn.Module:
    """Get a model instance based on the configuration.
    
    Args:
        config: Model configuration
    
    Returns:
        PyTorch model instance
    """
    model_name = config.model_name.lower()
    
    if model_name.startswith("resnet"):
        return _get_resnet(config)
    elif model_name.startswith("efficientnet"):
        return _get_efficientnet(config)
    elif model_name.startswith("vit"):
        return _get_vit(config)
    else:
        raise ValueError(f"Unknown model: {model_name}")


def _get_resnet(config: ModelConfig) -> nn.Module:
    """Get a ResNet model.
    
    Args:
        config: Model configuration
    
    Returns:
        ResNet model instance
    """
    model_name = config.model_name.lower()
    model_map = {
        "resnet18": models.resnet18,
        "resnet34": models.resnet34,
        "resnet50": models.resnet50,
        "resnet101": models.resnet101,
        "resnet152": models.resnet152,
    }
    
    if model_name not in model_map:
        raise ValueError(f"Unknown ResNet variant: {model_name}")
    
    model = model_map[model_name](pretrained=config.pretrained)
    num_ftrs = model.fc.in_features
    model.fc = nn.Linear(num_ftrs, config.num_classes)
    
    return model


def _get_efficientnet(config: ModelConfig) -> nn.Module:
    """Get an EfficientNet model.
    
    Args:
        config: Model configuration
    
    Returns:
        EfficientNet model instance
    """
    model_name = config.model_name.lower()
    model_map = {
        "efficientnet_b0": models.efficientnet_b0,
        "efficientnet_b1": models.efficientnet_b1,
        "efficientnet_b2": models.efficientnet_b2,
        "efficientnet_b3": models.efficientnet_b3,
        "efficientnet_b4": models.efficientnet_b4,
    }
    
    if model_name not in model_map:
        raise ValueError(f"Unknown EfficientNet variant: {model_name}")
    
    model = model_map[model_name](pretrained=config.pretrained)
    num_ftrs = model.classifier[1].in_features
    model.classifier[1] = nn.Linear(num_ftrs, config.num_classes)
    
    return model


def _get_vit(config: ModelConfig) -> nn.Module:
    """Get a Vision Transformer model.
    
    Args:
        config: Model configuration
    
    Returns:
        Vision Transformer model instance
    """
    model_name = config.model_name.lower()
    model_map = {
        "vit_b_16": models.vit_b_16,
        "vit_b_32": models.vit_b_32,
        "vit_l_16": models.vit_l_16,
        "vit_l_32": models.vit_l_32,
    }
    
    if model_name not in model_map:
        raise ValueError(f"Unknown ViT variant: {model_name}")
    
    model = model_map[model_name](pretrained=config.pretrained)
    num_ftrs = model.heads.head.in_features
    model.heads.head = nn.Linear(num_ftrs, config.num_classes)
    
    return model
