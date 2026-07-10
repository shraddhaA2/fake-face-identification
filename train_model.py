import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset
from torch.optim.lr_scheduler import ReduceLROnPlateau, CosineAnnealingLR, OneCycleLR
from torch.cuda.amp import GradScaler, autocast
import torchvision.transforms as transforms
import torchvision.transforms.functional as TF
from timm.data import RandAugment
from timm.loss import LabelSmoothingCrossEntropy
from timm.optim import AdamP
from tqdm import tqdm
import os
import numpy as np
import random
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score, average_precision_score
from typing import Tuple, Dict, Optional, List
import warnings
warnings.filterwarnings('ignore')

# Set random seeds for reproducibility
def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

set_seed(42)

# Import your model components
from src.models.deepfake_detector import build_model
from src.data.dataset import get_dataloaders  # Make sure this exists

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
        content_feature_dim: int = 1024,
        trace_feature_dim: int = 1024,
        num_classes: int = 2,
        dropout: float = 0.5
    ):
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
        
        # Initialize weights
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

# Set random seeds for reproducibility
def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

set_seed(42)

# Import your model components
from src.models.deepfake_detector import build_model
from src.data.dataset import get_dataloaders  # Make sure this exists

# Advanced data augmentation
class RandomPerspectiveWithRotation:
    def __init__(self, perspective=0.1, rotation=10, scale=(0.9, 1.1), p=0.5):
        self.perspective = perspective
        self.rotation = rotation
        self.scale = scale
        self.p = p
    
    def __call__(self, img):
        if random.random() < self.p:
            # Random perspective
            width, height = img.size
            startpoints = [[0, 0], [width-1, 0], [width-1, height-1], [0, height-1]]
            endpoints = []
            for x, y in startpoints:
                dx = random.uniform(-self.perspective, self.perspective) * width
                dy = random.uniform(-self.perspective, self.perspective) * height
                endpoints.append([x + dx, y + dy])
            
            # Apply perspective transform
            img = TF.perspective(
                img, 
                startpoints=startpoints,
                endpoints=endpoints,
                interpolation=TF.InterpolationMode.BILINEAR
            )
            
            # Random rotation and scale
            angle = random.uniform(-self.rotation, self.rotation)
            scale = random.uniform(*self.scale)
            img = TF.rotate(img, angle, interpolation=TF.InterpolationMode.BILINEAR)
            img = TF.affine(
                img,
                angle=0,
                translate=[0, 0],
                scale=scale,
                shear=0,
                interpolation=TF.InterpolationMode.BILINEAR
            )
        return img

def get_train_transforms():
    return transforms.Compose([
        transforms.RandomResizedCrop(256, scale=(0.7, 1.0), ratio=(0.8, 1.25)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomVerticalFlip(p=0.1),
        transforms.ColorJitter(
            brightness=0.2,
            contrast=0.2,
            saturation=0.2,
            hue=0.1
        ),
        transforms.RandomGrayscale(p=0.1),
        transforms.GaussianBlur(kernel_size=3, sigma=(0.1, 2.0)),
        transforms.RandomPosterize(bits=4, p=0.2),
        transforms.RandomAdjustSharpness(sharpness_factor=2, p=0.2),
        RandAugment(num_ops=2, magnitude=9),
        transforms.ToTensor(),
        transforms.RandomErasing(p=0.2, scale=(0.02, 0.2), ratio=(0.3, 3.3), value='random'),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

def get_val_transforms():
    return transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(256),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

def calculate_class_weights(data_dir):
    """Calculate class weights based on the dataset distribution"""
    import os
    from collections import Counter
    
    # Count samples for each class
    class_counts = Counter()
    for split in ['train', 'val']:
        for label in ['real', 'fake']:
            path = os.path.join(data_dir, split, label)
            if os.path.exists(path):
                class_counts[label] += len(os.listdir(path))
    
    # Calculate weights
    total = sum(class_counts.values())
    weights = {}
    for label, count in class_counts.items():
        weights[label] = total / (len(class_counts) * count)
    
    return [weights['real'], weights['fake']]

# Training configuration
config = {
    'data_dir': 'data/raw',
    'batch_size': 32,
    'num_workers': 4,
    'lr': 5e-4,
    'min_lr': 1e-6,
    'weight_decay': 1e-4,
    'epochs': 100,
    'warmup_epochs': 5,
    'gradient_accumulation_steps': 2,
    'max_grad_norm': 1.0,
    'label_smoothing': 0.1,
    'mixup_alpha': 0.2,
    'cutmix_alpha': 1.0,
    'patience': 10,
    'device': 'cuda' if torch.cuda.is_available() else 'cpu',
    'gradient_accumulation_steps': 2,
    'max_grad_norm': 1.0,
    'label_smoothing': 0.1,
    'mixup_alpha': 0.2,
    'cutmix_alpha': 1.0,
    'model': {
        'content_backbone': 'efficientnetv2_s',
        'content_pretrained': True,
        'content_feature_dim': 1280,
        'trace_feature_dim': 1024,
        'dropout': 0.3,
        'attention_heads': 8,
        'ffn_dim': 2048,
        'num_layers': 2
    }
}

class RandomPerspectiveWithRotation:
    def __init__(self, rotation=15, perspective=0.15, scale=(0.9, 1.1)):
        self.rotation = rotation
        self.perspective = perspective
        self.scale = scale

    def __call__(self, img):
        # Random rotation
        angle = random.uniform(-self.rotation, self.rotation)
        img = TF.rotate(img, angle)
        
        # Random perspective
        if random.random() < 0.5:
            start_points = [[0, 0], [img.size[0]-1, 0], [img.size[0]-1, img.size[1]-1], [0, img.size[1]-1]]
            end_points = []
            for x, y in start_points:
                dx = random.uniform(-self.perspective, self.perspective) * img.size[0]
                dy = random.uniform(-self.perspective, self.perspective) * img.size[1]
                end_points.append([x + dx, y + dy])
            
            # Ensure perspective is valid (no crossing lines)
            if self._is_convex(end_points):
                start_points = torch.tensor(start_points, dtype=torch.float32)
                end_points = torch.tensor(end_points, dtype=torch.float32)
                transform = self._get_perspective_transform(start_points, end_points)
                img = TF.perspective(img, start_points.tolist(), end_points.tolist())
        
        # Random scale
        scale = random.uniform(*self.scale)
        new_size = [int(dim * scale) for dim in img.size]
        img = TF.resize(img, new_size)
        
        # Random crop back to original size
        if scale > 1.0:
            i = random.randint(0, img.size[1] - img.size[1])
            j = random.randint(0, img.size[0] - img.size[0])
            img = TF.crop(img, i, j, img.size[1], img.size[0])
        
        return img
    
    def _is_convex(self, points):
        # Check if polygon is convex (no crossing lines)
        def cross(o, a, b):
            return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])
        
        n = len(points)
        if n < 3:
            return False
            
        # Check sign of cross products
        sign = 0
        for i in range(n):
            o = points[i]
            a = points[(i+1)%n]
            b = points[(i+2)%n]
            c = cross(o, a, b)
            if abs(c) < 1e-8:
                continue
            if sign == 0:
                sign = 1 if c > 0 else -1
            elif (c > 0 and sign < 0) or (c < 0 and sign > 0):
                return False
        return True
    
    def _get_perspective_transform(self, src, dst):
        # Calculate coefficients of perspective transform
        A = []
        for i in range(4):
            x, y = src[i]
            u, v = dst[i]
            A.append([x, y, 1, 0, 0, 0, -u*x, -u*y, -u])
            A.append([0, 0, 0, x, y, 1, -v*x, -v*y, -v])
        A = torch.tensor(A, dtype=torch.float32)
        
        # Solve for the homography matrix
        _, _, V = torch.svd(A)
        H = V[-1].reshape(3, 3)
        H = H / H[2, 2]  # Normalize
        
        return H

# Advanced data augmentation
def get_train_transforms():
    # Base transforms
    base_transforms = [
        transforms.RandomResizedCrop(256, scale=(0.8, 1.0), ratio=(0.9, 1.1)),
        transforms.RandomHorizontalFlip(p=0.5),
        RandomPerspectiveWithRotation(rotation=15, perspective=0.1, scale=(0.9, 1.1)),
        transforms.RandomApply([transforms.ColorJitter(
            brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1
        )], p=0.8),
        transforms.RandomGrayscale(p=0.1),
        transforms.RandomApply([transforms.GaussianBlur(
            kernel_size=(5, 5), sigma=(0.1, 2.0)
        )], p=0.5),
        transforms.ToTensor(),
        transforms.RandomErasing(p=0.2, scale=(0.02, 0.2), ratio=(0.3, 3.3), value='random'),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ]
    
    # Add RandAugment
    rand_augment = RandAugment(num_ops=2, magnitude=9)
    base_transforms.insert(4, rand_augment)
    
    return transforms.Compose(base_transforms)

# Validation transforms
val_transform = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(256),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

# Get train transforms
train_transform = get_train_transforms()

def mixup_data(x, y, alpha=1.0, device='cuda'):
    """Returns mixed inputs, pairs of targets, and lambda"""
    if alpha > 0:
        lam = np.random.beta(alpha, alpha)
    else:
        lam = 1

    batch_size = x.size(0)
    index = torch.randperm(batch_size).to(device)

    mixed_x = lam * x + (1 - lam) * x[index, :]
    y_a, y_b = y, y[index]
    return mixed_x, y_a, y_b, lam

def rand_bbox(size, lam):
    """Generate random bounding box for CutMix"""
    W = size[2]
    H = size[3]
    cut_rat = np.sqrt(1. - lam)
    cut_w = np.int(W * cut_rat)
    cut_h = np.int(H * cut_rat)

    # Uniform
    cx = np.random.randint(W)
    cy = np.random.randint(H)

    bbx1 = np.clip(cx - cut_w // 2, 0, W)
    bby1 = np.clip(cy - cut_h // 2, 0, H)
    bbx2 = np.clip(cx + cut_w // 2, 0, W)
    bby2 = np.clip(cy + cut_h // 2, 0, H)

    return bbx1, bby1, bbx2, bby2

def train_epoch(model, dataloader, criterion, optimizer, device, scaler=None, epoch=0, scheduler=None, config=None):
    model.train()
    running_loss = 0.0
    all_preds = []
    all_labels = []
    all_probs = []
    
    # Accumulation counter
    accumulation_steps = config.get('gradient_accumulation_steps', 1)
    
    for step, batch in enumerate(tqdm(dataloader, desc=f"Epoch {epoch+1}")):
        images = batch['image'].to(device)
        labels = batch['label'].to(device)
        
        # Apply mixup or cutmix
        mixup_enabled = config.get('mixup_alpha', 0) > 0 and np.random.random() < 0.5
        cutmix_enabled = config.get('cutmix_alpha', 0) > 0 and np.random.random() < 0.5 and not mixup_enabled
        
        if mixup_enabled:
            images, y_a, y_b, lam = mixup_data(
                images, labels, 
                alpha=config['mixup_alpha'], 
                device=device
        with autocast(enabled=scaler is not None):
            outputs, _ = model(inputs)
            loss_ce = criterion['ce'](outputs, targets)
            loss_focal = criterion['focal'](outputs, targets)
            
            # Get features for center loss
            with torch.no_grad():
                content_features = model.content_extractor(inputs)
                trace_features = model.trace_extractor(inputs)
                features = torch.cat([content_features, trace_features], dim=1)
            
            loss_center = criterion['center'](features, targets)
            
            # Combined loss with weighting
            loss = loss_ce + 0.5 * loss_focal + 0.05 * loss_center
            
            # Scale loss for gradient accumulation
            loss = loss / accumulation_steps
        
        # Backward pass
        if scaler is not None:
            scaler.scale(loss).backward()
        else:
            loss.backward()
        
        # Gradient accumulation
        if (i + 1) % accumulation_steps == 0 or (i + 1 == len(dataloader)):
            # Gradient clipping
            if scaler is not None:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                scaler.step(optimizer)
                scaler.update()
            else:
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.step()
            
            # Update learning rate
            if scheduler is not None:
                scheduler.step()
            
            # Zero gradients
            optimizer.zero_grad()
        
        # Statistics
        running_loss += loss.item() * accumulation_steps
        _, predicted = outputs.max(1)
        total += targets.size(0)
        correct += predicted.eq(targets).sum().item()
        
        # Update progress bar
        progress_bar.set_postfix({
            'loss': running_loss / (i + 1),
            'acc': 100. * correct / total,
            'lr': optimizer.param_groups[0]['lr']
        })
    
    epoch_loss = running_loss / len(dataloader)
    epoch_acc = 100. * correct / total
    
    return epoch_loss, epoch_acc

def validate(model, dataloader, criterion, device):
    model.eval()
    running_loss = 0.0
    correct = 0
    total = 0
    
    with torch.no_grad():
        for batch in tqdm(dataloader, desc="Validating"):
            inputs = batch['image'].to(device)
            targets = batch['label'].to(device)
            
            outputs, _ = model(inputs)
            loss_ce = criterion['ce'](outputs, targets)
            loss_focal = criterion['focal'](outputs, targets)
            
            # Get features for center loss
            content_features = model.content_extractor(inputs)
            trace_features = model.trace_extractor(inputs)
            features = torch.cat([content_features, trace_features], dim=1)
            
            loss_center = criterion['center'](features, targets)
            
            # Combined loss with weighting
            loss = loss_ce + 0.5 * loss_focal + 0.05 * loss_center
            
            running_loss += loss.item()
            _, predicted = outputs.max(1)
            total += targets.size(0)
            correct += predicted.eq(targets).sum().item()
    
    epoch_loss = running_loss / len(dataloader)
    epoch_acc = 100. * correct / total
    
    return epoch_loss, epoch_acc

class FocalLoss(nn.Module):
    def __init__(self, alpha=1, gamma=2, reduction='mean'):
        super(FocalLoss, self).__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.reduction = reduction

    def forward(self, inputs, targets):
        ce_loss = F.cross_entropy(inputs, targets, reduction='none')
        pt = torch.exp(-ce_loss)
        focal_loss = self.alpha * (1-pt)**self.gamma * ce_loss
        
        if self.reduction == 'mean':
            return focal_loss.mean()
        elif self.reduction == 'sum':
            return focal_loss.sum()
        else:
            return focal_loss

class CenterLoss(nn.Module):
    def __init__(self, num_classes=2, feat_dim=1024, device='cuda'):
        super(CenterLoss, self).__init__()
        self.num_classes = num_classes
        self.feat_dim = feat_dim
        self.device = device
        self.centers = nn.Parameter(torch.randn(self.num_classes, self.feat_dim).to(device))
        
    def forward(self, x, labels):
        batch_size = x.size(0)
        distmat = torch.pow(x, 2).sum(dim=1, keepdim=True).expand(batch_size, self.num_classes) + \
                 torch.pow(self.centers, 2).sum(dim=1, keepdim=True).expand(self.num_classes, batch_size).t()
        distmat.addmm_(1, -2, x, self.centers.t())
        
        classes = torch.arange(self.num_classes).long().to(self.device)
        labels = labels.unsqueeze(1).expand(batch_size, self.num_classes)
        mask = labels.eq(classes.expand(batch_size, self.num_classes))
        
        dist = distmat * mask.float()
        loss = dist.clamp(min=1e-12, max=1e+12).sum() / batch_size
        
        return loss

def main():
    # Setup device
    device = torch.device(config['device'])
    print(f"Using device: {device}")
    
    # Create model with enhanced architecture
    model = build_model(
        model_name='deepfake_detector',
        content_backbone='efficientnet_v2_s',
        content_pretrained=True,
        num_classes=2,
        dropout=0.3,
        num_heads=8,
        ffn_dim=2048
    ).to(device)
    
    # Advanced loss functions
    criterion = {
        'ce': nn.CrossEntropyLoss(weight=class_weights),
        'focal': FocalLoss(alpha=0.25, gamma=2.0),
        'center': CenterLoss(num_classes=2, feat_dim=1024 + 1024, device=device)  # content_feature_dim + trace_feature_dim
    }

    # Optimizer with weight decay and gradient clipping
    optimizer = AdamP(
        model.parameters(),
        lr=config['lr'],
        weight_decay=config['weight_decay'],
        eps=1e-8
    )
    
    # Learning rate scheduler with warmup
    from torch.optim.lr_scheduler import OneCycleLR
    scheduler = OneCycleLR(
        optimizer,
        max_lr=config['lr'],
        steps_per_epoch=len(train_loader),
        epochs=config['epochs'],
        pct_start=0.1,
        anneal_strategy='cos',
        div_factor=25.0,
        final_div_factor=10000.0
    )

    # Main scheduler (cosine annealing with restarts)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(
        optimizer,
        T_0=10,  # Number of iterations for the first restart
        T_mult=1,  # A factor increases T_i after a restart
        eta_min=config['min_lr']
    )

    # Gradient scaler for mixed precision training
    scaler = GradScaler()

    # Load data
    train_loader, val_loader, _ = get_dataloaders(
        data_dir=config['data_dir'],
        batch_size=config['batch_size'],
        num_workers=config['num_workers'],
        train_transform=train_transform,
        val_transform=val_transform
    )

    # Training loop with mixed precision and gradient accumulation
    best_val_acc = 0.0
    patience_counter = 0

    for epoch in range(config['epochs']):
        # Train for one epoch
        train_metrics = train_epoch(
            model,
            train_loader,
            optimizer,
            criterion,
            device,
            epoch,
            scaler,
            config
        )

        # Validate
        val_metrics = validate(
            model,
            val_loader,
            criterion,
            device
        )

        # Update learning rate
        if epoch < config['warmup_epochs']:
            warmup_scheduler.step()
        else:
            scheduler.step()

        # Print progress
        print(f'Epoch {epoch+1}/{config["epochs"]} - '
              f'Train Loss: {train_metrics["loss"]:.4f} - '
              f'Train Acc: {train_metrics["accuracy"]:.4f} - '
              f'Val Loss: {val_metrics["loss"]:.4f} - '
              f'Val Acc: {val_metrics["accuracy"]:.4f} - '
              f'Val AUC-ROC: {val_metrics["auc_roc"]:.4f} - '
              f'Val AUC-PR: {val_metrics["auc_pr"]:.4f}')

        # Early stopping and model checkpointing
        if val_metrics["accuracy"] > best_val_acc:
            print(f"Validation accuracy improved from {best_val_acc:.4f} to {val_metrics['accuracy']:.4f}")
            best_val_acc = val_metrics["accuracy"]
            patience_counter = 0
            
            # Save full model with additional metadata
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'scheduler_state_dict': scheduler['scheduler'].state_dict(),
                'train_metrics': train_metrics,
                'val_metrics': val_metrics,
                'config': config
            }, 'best_model.pth')
            
            patience_counter = 0
        else:
            patience_counter += 1
            print(f"No improvement for {patience_counter}/{config['patience']} epochs")
            if patience_counter >= config['patience']:
                print("Early stopping!")
                break

if __name__ == "__main__":
    main()
