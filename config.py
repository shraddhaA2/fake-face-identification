import os
from dataclasses import dataclass
from typing import Optional, Tuple

@dataclass
class Config:
    # Dataset
    dataset_name: str = "faceforensics"
    data_dir: str = "data/faceforensics"
    image_size: Tuple[int, int] = (256, 256)
    
    # Model
    backbone: str = "resnet50"  # or "efficientnet_b4"
    pretrained: bool = True
    num_classes: int = 2  # real vs fake
    
    # Training
    batch_size: int = 32
    num_workers: int = 4
    epochs: int = 50
    lr: float = 1e-4
    weight_decay: float = 1e-4
    
    # Learning rate scheduling
    lr_patience: int = 3
    lr_factor: float = 0.5
    min_lr: float = 1e-7
    
    # Early stopping
    early_stop_patience: int = 5
    
    # Model saving
    save_dir: str = "checkpoints"
    
    # Logging
    log_dir: str = "logs"
    log_freq: int = 10  # Log every N batches
    
    # FaceForensics specific
    ff_compression: str = "c23"  # c0, c23, or c40
    ff_types: tuple = ("Deepfakes", "Face2Face", "FaceSwap", "NeuralTextures", "FaceShifter")
    
    def __post_init__(self):
        # Create necessary directories
        os.makedirs(self.save_dir, exist_ok=True)
        os.makedirs(self.log_dir, exist_ok=True)
        os.makedirs(os.path.join(self.data_dir, "train"), exist_ok=True)
        os.makedirs(os.path.join(self.data_dir, "val"), exist_ok=True)
        os.makedirs(os.path.join(self.data_dir, "test"), exist_ok=True)

# Create config instance
cfg = Config()
