import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, Optional, Tuple

from src.features.content_extractor import ContentFeatureExtractor
from src.features.trace_extractor import TraceFeatureExtractor

class DeepFakeDetector(nn.Module):
    """
    DeepFake Detection Model that combines content and trace features.
    
    This model uses two parallel feature extractors:
    1. Content Feature Extractor: Captures high-level semantic features
    2. Trace Feature Extractor: Captures forensic artifacts and noise patterns
    
    The features from both extractors are concatenated and passed through a classification head.
    """
    
    def __init__(
        self,
        content_backbone: str = 'resnet50',
        content_pretrained: bool = True,
        content_feature_dim: int = 1280,
        trace_feature_dim: int = 1024,
        num_classes: int = 2,
        dropout: float = 0.3,
        num_heads: int = 8,
        ffn_dim: int = 2048
    ):
        """
        Initialize the DeepFake detector.
        
        Args:
            content_backbone: Backbone architecture for content feature extraction
            content_pretrained: Whether to use pretrained weights for the content backbone
            content_feature_dim: Dimensionality of content features
            trace_feature_dim: Dimensionality of trace features
            num_classes: Number of output classes (2 for real/fake)
            dropout: Dropout probability
        """
        super().__init__()
        
        # Initialize feature extractors
        self.content_extractor = ContentFeatureExtractor(
            backbone=content_backbone,
            pretrained=content_pretrained,
            feature_dim=content_feature_dim
        )
        
        self.trace_extractor = TraceFeatureExtractor()
        
        # Classification head
        self.classifier = nn.Sequential(
            nn.Linear(content_feature_dim + trace_feature_dim, 1024),
            nn.BatchNorm1d(1024),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            
            nn.Linear(1024, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout/2),
            
            nn.Linear(512, num_classes)
        )
        
        self._initialize_weights()
    
    def _initialize_weights(self):
        """Initialize weights for classification layers"""
        for m in self.classifier.modules():
            if isinstance(m, nn.Linear):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.BatchNorm1d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
    
    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        """
        Forward pass through the model.
        
        Args:
            x: Input tensor of shape (batch_size, 3, H, W)
            
        Returns:
            tuple: (logits, features_dict)
                - logits: Classification logits (batch_size, num_classes)
                - features_dict: Dictionary containing intermediate features
        """
        # Extract content features
        content_features = self.content_extractor(x)
        
        # Extract trace features
        trace_features = self.trace_extractor(x)
        
        # Concatenate features
        combined_features = torch.cat([content_features, trace_features], dim=1)
        
        # Get classification logits
        logits = self.classifier(combined_features)
        
        # Prepare features dictionary for visualization/interpretation
        features_dict = {
            'content_features': content_features,
            'trace_features': trace_features,
            'combined_features': combined_features
        }
        
        return logits, features_dict
    
    def get_feature_maps(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        """
        Get feature maps for visualization.
        
        Args:
            x: Input tensor of shape (batch_size, 3, H, W)
            
        Returns:
            Dictionary containing feature maps from different layers
        """
        with torch.no_grad():
            # Get content feature maps
            content_feature_maps = self.content_extractor.get_feature_maps(x)
            
            # Get trace feature visualizations
            trace_visualizations = self.trace_extractor.get_visualization(x)
            
            # Combine all feature maps
            feature_maps = {**content_feature_maps, **trace_visualizations}
            
            return feature_maps
    
    def get_attention_maps(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        """
        Get attention maps for model interpretability.
        
        Args:
            x: Input tensor of shape (batch_size, 3, H, W)
            
        Returns:
            Dictionary containing attention maps
        """
        with torch.no_grad():
            # Get feature maps
            feature_maps = self.get_feature_maps(x)
            
            # Get predictions and features
            logits, features = self.forward(x)
            
            # Get gradients of the output with respect to the feature maps
            # This is a simplified version of Grad-CAM
            if 'layer4' in feature_maps:
                # For ResNet-like backbones
                target_layer = feature_maps['layer4']
                
                # Register hooks to get gradients
                target_layer.requires_grad_(True)
                
                def backward_hook(module, grad_in, grad_out):
                    self._gradients = grad_out[0]
                
                handle = target_layer.register_backward_hook(backward_hook)
                
                # Forward pass
                logits = self.forward(x)[0]
                
                # Backward pass for the predicted class
                pred_class = logits.argmax(dim=1)
                one_hot = torch.zeros_like(logits)
                one_hot[torch.arange(logits.size(0)), pred_class] = 1.0
                logits.backward(gradient=one_hot, retain_graph=True)
                
                # Remove hook
                handle.remove()
                
                # Get gradients and feature maps
                gradients = self._gradients
                weights = torch.mean(gradients, dim=(2, 3), keepdim=True)
                
                # Weighted combination of feature maps
                cam = torch.sum(weights * target_layer, dim=1, keepdim=True)
                cam = F.relu(cam)
                cam = F.interpolate(cam, size=x.shape[2:], mode='bilinear', align_corners=False)
                
                # Normalize
                cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)
                
                feature_maps['attention'] = cam
            
            return feature_maps


def build_model(
    model_name: str = 'deepfake_detector',
    num_classes: int = 2,
    **kwargs
) -> nn.Module:
    """
    Build a deepfake detection model.
    
    Args:
        model_name: Name of the model to build
        num_classes: Number of output classes
        **kwargs: Additional arguments for the model
        
    Returns:
        nn.Module: The constructed model
    """
    if model_name == 'deepfake_detector':
        return DeepFakeDetector(num_classes=num_classes, **kwargs)
    else:
        raise ValueError(f"Unknown model: {model_name}")
