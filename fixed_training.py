import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim.lr_scheduler import ReduceLROnPlateau
from torch.utils.data import DataLoader, WeightedRandomSampler
from torch.cuda.amp import GradScaler, autocast
from torchvision import transforms
import numpy as np
from tqdm import tqdm
import os
from datetime import datetime
# Import your model and dataset
from src.models.deepfake_detector import build_model
from src.datasets.face_forensics import FaceForensicsDataset
from diagnose import diagnose_model, check_data_loading
# Configuration
config = {
    'batch_size': 16,
    'num_workers': 4,
    'learning_rate': 1e-4,
    'weight_decay': 1e-5,
    'num_epochs': 50,
    'model_path': 'best_model.pth',
    'data_dir': 'data/processed',
    'use_amp': True,
    'device': 'cuda' if torch.cuda.is_available() else 'cpu'
}
class FocalLoss(nn.Module):
    def __init__(self, alpha=0.25, gamma=2.0):
        super(FocalLoss, self).__init__()
        self.alpha = alpha
        self.gamma = gamma
    def forward(self, inputs, targets):
        ce_loss = nn.functional.cross_entropy(inputs, targets, reduction='none')
        pt = torch.exp(-ce_loss)
        focal_loss = self.alpha * (1-pt)**self.gamma * ce_loss
        return focal_loss.mean()
def get_class_weights(dataset):
    """Calculate class weights for imbalanced dataset"""
    targets = [label for _, label in dataset]
    class_counts = np.bincount(targets)
    class_weights = 1. / torch.tensor(class_counts, dtype=torch.float32)
    return class_weights
def create_dataloaders():
    # Data augmentation and normalization
    train_transform = transforms.Compose([
        transforms.Resize((256, 256)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(10),
        transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], 
                           std=[0.229, 0.224, 0.225])
    ])
    val_transform = transforms.Compose([
        transforms.Resize((256, 256)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], 
                           std=[0.229, 0.224, 0.225])
    ])
    # Create datasets
    train_dataset = FaceForensicsDataset(
        root=config['data_dir'],
        split='train',
        transform=train_transform
    )
    val_dataset = FaceForensicsDataset(
        root=config['data_dir'],
        split='val',
        transform=val_transform
    )
    # Calculate class weights for imbalanced dataset
    class_weights = get_class_weights(train_dataset)
    sample_weights = [class_weights[t] for t in train_dataset.targets]
    sampler = WeightedRandomSampler(
        weights=sample_weights,
        num_samples=len(sample_weights),
        replacement=True
    )
    # Create dataloaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=config['batch_size'],
        sampler=sampler,
        num_workers=config['num_workers'],
        pin_memory=True,
        drop_last=True
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=config['batch_size'],
        shuffle=False,
        num_workers=config['num_workers'],
        pin_memory=True
    )
    return train_loader, val_loader
def train_epoch(model, dataloader, criterion, optimizer, scaler, device):
    model.train()
    total_loss = 0
    correct = 0
    total = 0
    for inputs, labels in tqdm(dataloader, desc="Training", leave=False):
        inputs, labels = inputs.to(device), labels.to(device)
        optimizer.zero_grad()
        with autocast(enabled=config['use_amp']):
            outputs, _ = model(inputs)
            loss = criterion(outputs, labels)
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        total_loss += loss.item() * inputs.size(0)
        _, predicted = outputs.max(1)
        total += labels.size(0)
        correct += predicted.eq(labels).sum().item()
    return total_loss / len(dataloader.dataset), 100. * correct / total
def validate(model, dataloader, criterion, device):
    model.eval()
    total_loss = 0
    correct = 0
    total = 0
    with torch.no_grad():
        for inputs, labels in tqdm(dataloader, desc="Validating", leave=False):
            inputs, labels = inputs.to(device), labels.to(device)
            outputs, _ = model(inputs)
            loss = criterion(outputs, labels)
            total_loss += loss.item() * inputs.size(0)
            _, predicted = outputs.max(1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()
    return total_loss / len(dataloader.dataset), 100. * correct / total
def main():
    print(f"Using device: {config['device']}")
    # Create dataloaders
    print("Loading data...")
    train_loader, val_loader = create_dataloaders()
    # Check data loading
    check_data_loading(train_loader.dataset)
    # Initialize model
    print("Initializing model...")
    model = build_model(
        model_name='deepfake_detector',
        content_backbone='resnet50',
        content_pretrained=True,
        num_classes=2
    ).to(config['device'])
    # Loss function with class weights
    criterion = FocalLoss()
    # Optimizer with weight decay
    optimizer = optim.AdamW(
        model.parameters(),
        lr=config['learning_rate'],
        weight_decay=config['weight_decay']
    )
    # Learning rate scheduler
    scheduler = ReduceLROnPlateau(
        optimizer, 
        mode='max', 
        factor=0.5, 
        patience=3, 
        verbose=True
    )
    # Mixed precision training
    scaler = GradScaler(enabled=config['use_amp'])
    # Training loop
    best_val_acc = 0
    early_stop_counter = 0
    early_stop_patience = 5
    for epoch in range(config['num_epochs']):
        print(f"\nEpoch {epoch+1}/{config['num_epochs']}")
        # Train
        train_loss, train_acc = train_epoch(
            model, train_loader, criterion, optimizer, scaler, config['device']
        )
        # Validate
        val_loss, val_acc = validate(
            model, val_loader, criterion, config['device']
        )
        # Update learning rate
        scheduler.step(val_acc)
        # Print metrics
        print(f"Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.2f}%")
        print(f"Val Loss: {val_loss:.4f} | Val Acc: {val_acc:.2f}%")
        # Save best model
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'val_acc': val_acc,
                'config': config
            }, config['model_path'])
            print(f"Saved best model with val acc: {val_acc:.2f}%")
            early_stop_counter = 0
        else:
            early_stop_counter += 1
            if early_stop_counter >= early_stop_patience:
                print(f"\nEarly stopping triggered after {epoch+1} epochs")
                break
        # Run diagnostics every 5 epochs
        if (epoch + 1) % 5 == 0:
            print("\nRunning diagnostics...")
            diagnose_model(model, val_loader, config['device'], class_names=['Real', 'Fake'])
    print("\nTraining complete!")
    print(f"Best validation accuracy: {best_val_acc:.2f}%")
if __name__ == "__main__":
    main()
