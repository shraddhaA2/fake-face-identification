import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import cv2
from typing import Tuple, Dict, Optional

class TraceFeatureExtractor(nn.Module):
    """
    Trace Feature Extractor that captures forensic artifacts from images.
    Implements PRNU extraction, frequency domain analysis, and compression artifact detection.
    """
    def __init__(self, prnu_window_size=128, fft_window_size=64, num_fft_features=1024):
        """
        Initialize the trace feature extractor.
        
        Args:
            prnu_window_size (int): Window size for PRNU extraction
            fft_window_size (int): Window size for FFT analysis
            num_fft_features (int): Number of FFT coefficients to keep
        """
        super().__init__()
        self.prnu_window_size = prnu_window_size
        self.fft_window_size = fft_window_size
        self.num_fft_features = num_fft_features
        
        # Learnable parameters for feature fusion
        self.fc_prnu = nn.Linear(prnu_window_size * prnu_window_size, 512)
        self.fc_fft = nn.Linear(num_fft_features, 512)
        self.fc_fusion = nn.Linear(512 * 2, 1024)  # Fused feature dimension
        
        # Batch norm layers
        self.bn_prnu = nn.BatchNorm1d(512)
        self.bn_fft = nn.BatchNorm1d(512)
        self.bn_fusion = nn.BatchNorm1d(1024)
        
        # Dropout
        self.dropout = nn.Dropout(0.5)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass through the trace feature extractor.
        
        Args:
            x (torch.Tensor): Input tensor of shape (batch_size, 3, H, W)
            
        Returns:
            torch.Tensor: Extracted trace features of shape (batch_size, 1024)
        """
        batch_size = x.size(0)
        
        # Convert to grayscale for PRNU and FFT analysis
        x_gray = 0.299 * x[:, 0] + 0.587 * x[:, 1] + 0.114 * x[:, 2]
        x_gray = x_gray.unsqueeze(1)  # Add channel dimension
        
        # Extract PRNU features
        prnu_features = self._extract_prnu_features(x_gray)
        prnu_features = F.relu(self.bn_prnu(self.fc_prnu(prnu_features)))
        prnu_features = self.dropout(prnu_features)
        
        # Extract FFT features
        fft_features = self._extract_fft_features(x_gray)
        fft_features = F.relu(self.bn_fft(self.fc_fft(fft_features)))
        fft_features = self.dropout(fft_features)
        
        # Fuse features
        combined = torch.cat([prnu_features, fft_features], dim=1)
        features = F.relu(self.bn_fusion(self.fc_fusion(combined)))
        
        return features
    
    def _extract_prnu_features(self, x_gray: torch.Tensor) -> torch.Tensor:
        """
        Extract PRNU (Photo Response Non-Uniformity) features.
        
        Args:
            x_gray (torch.Tensor): Grayscale image tensor (batch_size, 1, H, W)
            
        Returns:
            torch.Tensor: PRNU features
        """
        # Simple high-pass filter to extract noise residuals
        kernel = torch.tensor([
            [0, -1, 0],
            [-1, 4, -1],
            [0, -1, 0]
        ], dtype=torch.float32, device=x_gray.device).view(1, 1, 3, 3)
        
        # Apply high-pass filter
        noise_residual = F.conv2d(x_gray, kernel, padding=1)
        
        # Extract patches
        patches = F.unfold(noise_residual, kernel_size=self.prnu_window_size, 
                          stride=self.prnu_window_size // 2)
        
        # Flatten patches and take mean across spatial dimensions
        features = patches.mean(dim=2)
        
        return features
    
    def _extract_fft_features(self, x_gray: torch.Tensor) -> torch.Tensor:
        """
        Extract frequency domain features using FFT.
        
        Args:
            x_gray (torch.Tensor): Grayscale image tensor (batch_size, 1, H, W)
            
        Returns:
            torch.Tensor: FFT features
        """
        batch_size, _, h, w = x_gray.shape
        
        # Pad to make dimensions divisible by window size
        pad_h = (self.fft_window_size - h % self.fft_window_size) % self.fft_window_size
        pad_w = (self.fft_window_size - w % self.fft_window_size) % self.fft_window_size
        
        if pad_h > 0 or pad_w > 0:
            x_padded = F.pad(x_gray, (0, pad_w, 0, pad_h), mode='reflect')
        else:
            x_padded = x_gray
        
        # Extract patches
        patches = x_padded.unfold(2, self.fft_window_size, self.fft_window_size // 2)
        patches = patches.unfold(3, self.fft_window_size, self.fft_window_size // 2)
        
        # Reshape for batch processing
        patches = patches.contiguous().view(batch_size, 1, -1, self.fft_window_size, self.fft_window_size)
        patches = patches.permute(0, 2, 1, 3, 4)  # (batch, n_patches, 1, h, w)
        
        # Compute FFT
        patches_fft = torch.fft.fft2(patches, dim=(-2, -1))
        patches_fft = torch.abs(patches_fft)
        
        # Take log of magnitude and normalize
        patches_fft = torch.log1p(patches_fft)
        patches_fft_mean = patches_fft.mean(dim=(-2, -1), keepdim=True)
        patches_fft_std = patches_fft.std(dim=(-2, -1), keepdim=True) + 1e-6
        patches_fft = (patches_fft - patches_fft_mean) / patches_fft_std
        
        # Flatten FFT coefficients
        patches_fft = patches_fft.reshape(batch_size, -1)
        
        # Select top-k FFT coefficients by variance
        if patches_fft.size(1) > self.num_fft_features:
            # Compute variance of each coefficient across batch
            var = patches_fft.var(dim=0)
            # Select top-k most variable coefficients
            _, indices = torch.topk(var, self.num_fft_features)
            patches_fft = patches_fft[:, indices]
        
        return patches_fft
    
    def get_visualization(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        """
        Get visualization of trace features for interpretability.
        
        Args:
            x (torch.Tensor): Input tensor (batch_size, 3, H, W)
            
        Returns:
            Dict[str, torch.Tensor]: Dictionary containing visualizations
        """
        with torch.no_grad():
            # Convert to grayscale
            x_gray = 0.299 * x[:, 0] + 0.587 * x[:, 1] + 0.114 * x[:, 2]
            x_gray = x_gray.unsqueeze(1)  # Add channel dimension
            
            # Get PRNU noise residual
            device = x.device if torch.is_tensor(x) else 'cpu'
            kernel = torch.tensor([
                [0, -1, 0],
                [-1, 4, -1],
                [0, -1, 0]
            ], dtype=torch.float32, device=device).view(1, 1, 3, 3)
            prnu_residual = F.conv2d(x_gray, kernel, padding=1).abs()
            
            # Get FFT magnitude
            x_fft = torch.fft.fft2(x_gray, dim=(-2, -1))
            x_fft_shifted = torch.fft.fftshift(x_fft, dim=(-2, -1))
            fft_magnitude = torch.log1p(torch.abs(x_fft_shifted))
            
            return {
                'prnu_residual': prnu_residual,
                'fft_magnitude': fft_magnitude
            }
