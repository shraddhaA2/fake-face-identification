import torch
import torch.nn as nn
from torchvision import models
from efficientnet_pytorch import EfficientNet

class ContentFeatureExtractor(nn.Module):
    """
    Content Feature Extractor using a CNN backbone.
    Extracts high-level semantic features from the input image.
    """
    def __init__(self, backbone='resnet50', pretrained=True, feature_dim=2048):
        """
        Initialize the content feature extractor.
        
        Args:
            backbone (str): Backbone architecture ('resnet50', 'efficientnet-b4', etc.)
            pretrained (bool): Whether to use pretrained weights
            feature_dim (int): Dimensionality of the output features
        """
        super().__init__()
        self.backbone_name = backbone
        self.pretrained = pretrained
        self.feature_dim = feature_dim
        
        # Initialize backbone
        if 'resnet' in backbone.lower():
            self.backbone = self._init_resnet(backbone)
        elif 'efficientnet' in backbone.lower():
            self.backbone = self._init_efficientnet(backbone)
        else:
            raise ValueError(f"Unsupported backbone: {backbone}")
        
        # Freeze batch norm layers
        self._freeze_bn()
    
    def _init_resnet(self, backbone):
        """Initialize ResNet backbone"""
        if backbone == 'resnet18':
            model = models.resnet18(pretrained=self.pretrained)
            in_features = 512
        elif backbone == 'resnet34':
            model = models.resnet34(pretrained=self.pretrained)
            in_features = 512
        elif backbone == 'resnet50':
            model = models.resnet50(pretrained=self.pretrained)
            in_features = 2048
        elif backbone == 'resnet101':
            model = models.resnet101(pretrained=self.pretrained)
            in_features = 2048
        else:
            raise ValueError(f"Unsupported ResNet variant: {backbone}")
        
        # Remove the last fully connected layer
        modules = list(model.children())[:-1]
        backbone = nn.Sequential(*modules)
        
        # Add a projection head if needed
        if in_features != self.feature_dim:
            self.projection = nn.Linear(in_features, self.feature_dim)
        else:
            self.projection = nn.Identity()
            
        return backbone
    
    def _init_efficientnet(self, backbone):
        """Initialize EfficientNet backbone"""
        if not hasattr(EfficientNet, 'from_pretrained'):
            raise ImportError("efficientnet_pytorch package is required for EfficientNet backbones")
        
        if self.pretrained:
            model = EfficientNet.from_pretrained(backbone)
        else:
            model = EfficientNet.from_name(backbone)
        
        # Remove the last fully connected layer
        backbone = model.extract_features
        
        # Get the output channels of the backbone
        if 'b0' in backbone:
            in_features = 1280
        elif 'b4' in backbone:
            in_features = 1792
        else:
            in_features = model._fc.in_features
        
        # Add a projection head if needed
        if in_features != self.feature_dim:
            self.projection = nn.Linear(in_features, self.feature_dim)
        else:
            self.projection = nn.Identity()
            
        return backbone
    
    def _freeze_bn(self):
        """Freeze BatchNorm layers"""
        for module in self.modules():
            if isinstance(module, nn.BatchNorm2d):
                module.eval()
                module.weight.requires_grad = False
                module.bias.requires_grad = False
    
    def forward(self, x):
        """
        Forward pass
        
        Args:
            x (torch.Tensor): Input tensor of shape (batch_size, 3, H, W)
            
        Returns:
            torch.Tensor: Extracted features of shape (batch_size, feature_dim)
        """
        features = self.backbone(x)
        
        # Global average pooling
        if features.dim() > 2:  # If features are spatial (B, C, H, W)
            features = torch.flatten(features, 1)
            
        # Project to desired dimension if needed
        features = self.projection(features)
        
        return features

    def get_feature_maps(self, x):
        """
        Get intermediate feature maps for visualization
        
        Args:
            x (torch.Tensor): Input tensor
            
        Returns:
            dict: Dictionary containing feature maps at different levels
        """
        if 'resnet' in self.backbone_name.lower():
            return self._get_resnet_feature_maps(x)
        else:
            # For other backbones, return the last conv features
            return {'features': self.backbone(x)}
    
    def _get_resnet_feature_maps(self, x):
        """Extract feature maps from different layers of ResNet"""
        # This is a simplified version - you might want to extract from specific layers
        x = self.backbone[0](x)  # conv1
        x = self.backbone[1](x)  # bn1
        x = self.backbone[2](x)  # relu
        x = self.backbone[3](x)  # maxpool
        
        layer1 = self.backbone[4](x)  # layer1
        layer2 = self.backbone[5](layer1)  # layer2
        layer3 = self.backbone[6](layer2)  # layer3
        layer4 = self.backbone[7](layer3)  # layer4
        
        return {
            'layer1': layer1,
            'layer2': layer2,
            'layer3': layer3,
            'layer4': layer4
        }
