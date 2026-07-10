import os
import time
import argparse
import json
import numpy as np
from tqdm import tqdm
from datetime import datetime
from collections import defaultdict

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, WeightedRandomSampler
from torch.optim.lr_scheduler import OneCycleLR, ReduceLROnPlateau
from torch.cuda.amp import GradScaler, autocast

from data.dataset import get_dataloaders
from models.deepfake_detector import build_model
from utils.metrics import AverageMeter, accuracy
from utils.logger import setup_logger
from utils.early_stopping import EarlyStopping


def parse_args():
    parser = argparse.ArgumentParser(description='Train DeepFake Detection Model')
    
    # Dataset parameters
    parser.add_argument('--data_dir', type=str, default='data/raw',
                        help='Path to dataset directory')
    parser.add_argument('--dataset', type=str, default='faceforensics++',
                        choices=['faceforensics++', 'celeb-df', 'custom'],
                        help='Dataset name')
    
    # Model parameters
    parser.add_argument('--model', type=str, default='deepfake_detector',
                        help='Model architecture')
    parser.add_argument('--content_backbone', type=str, default='resnet50',
                        help='Backbone architecture for content features')
    parser.add_argument('--content_pretrained', action='store_true',
                        help='Use pretrained weights for content backbone')
    parser.add_argument('--num_classes', type=int, default=2,
                        help='Number of classes')
    
    # Training parameters
    parser.add_argument('--epochs', type=int, default=50,
                        help='Number of epochs to train')
    parser.add_argument('--batch_size', type=int, default=32,
                        help='Batch size')
    parser.add_argument('--lr', type=float, default=1e-4,
                        help='Learning rate')
    parser.add_argument('--weight_decay', type=float, default=1e-5,
                        help='Weight decay')
    parser.add_argument('--momentum', type=float, default=0.9,
                        help='Momentum for SGD')
    parser.add_argument('--optimizer', type=str, default='adam',
                        choices=['adam', 'sgd', 'adamw'],
                        help='Optimizer')
    
    # Learning rate scheduling
    parser.add_argument('--lr_patience', type=int, default=5,
                        help='Patience for learning rate reduction')
    parser.add_argument('--lr_factor', type=float, default=0.5,
                        help='Factor for learning rate reduction')
    
    # Early stopping
    parser.add_argument('--early_stop', action='store_true',
                        help='Enable early stopping')
    parser.add_argument('--patience', type=int, default=10,
                        help='Patience for early stopping')
    
    # Checkpointing
    parser.add_argument('--resume', type=str, default=None,
                        help='Path to checkpoint to resume from')
    parser.add_argument('--save_dir', type=str, default='models',
                        help='Directory to save models')
    parser.add_argument('--save_freq', type=int, default=5,
                        help='Frequency to save models (epochs)')
    
    # Misc
    parser.add_argument('--seed', type=int, default=42,
                        help='Random seed')
    parser.add_argument('--num_workers', type=int, default=4,
                        help='Number of workers for data loading')
    parser.add_argument('--gpu', type=int, default=0,
                        help='GPU ID (default: 0)')
    
    return parser.parse_args()


def setup_environment(args):
    """Set up random seeds and device."""
    # Set random seeds
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    
    # Set device
    device = torch.device(f'cuda:{args.gpu}' if torch.cuda.is_available() else 'cpu')
    
    # Create save directory
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    args.save_dir = os.path.join(args.save_dir, f'{args.model}_{timestamp}')
    os.makedirs(args.save_dir, exist_ok=True)
    
    # Save config
    with open(os.path.join(args.save_dir, 'config.json'), 'w') as f:
        json.dump(vars(args), f, indent=2)
    
    # Setup logger
    logger = setup_logger('train', os.path.join(args.save_dir, 'train.log'))
    
    return device, logger


def create_model(args, device):
    """Create model, criterion, and optimizer."""
    # Create model
    model = build_model(
        model_name=args.model,
        content_backbone=args.content_backbone,
        content_pretrained=args.content_pretrained,
        num_classes=args.num_classes
    )
    model = model.to(device)
    
    # Criterion
    criterion = nn.CrossEntropyLoss()
    
    # Optimizer
    if args.optimizer == 'adam':
        optimizer = optim.Adam(
            model.parameters(),
            lr=args.lr,
            weight_decay=args.weight_decay
        )
    elif args.optimizer == 'adamw':
        optimizer = optim.AdamW(
            model.parameters(),
            lr=args.lr,
            weight_decay=args.weight_decay
        )
    else:  # sgd
        optimizer = optim.SGD(
            model.parameters(),
            lr=args.lr,
            momentum=args.momentum,
            weight_decay=args.weight_decay
        )
    
    # Learning rate scheduler
    scheduler = ReduceLROnPlateau(
        optimizer,
        mode='max',  # Monitor validation accuracy
        factor=args.lr_factor,
        patience=args.lr_patience,
        verbose=True
    )
    
    # Early stopping
    early_stopping = None
    if args.early_stop:
        early_stopping = EarlyStopping(
            patience=args.patience,
            verbose=True,
            path=os.path.join(args.save_dir, 'checkpoint.pt')
        )
    
    return model, criterion, optimizer, scheduler, early_stopping


def train_epoch(model, dataloader, criterion, optimizer, device, epoch, logger, scaler=None):
    """Train for one epoch with mixed precision training."""
    model.train()
    
    losses = AverageMeter()
    top1 = AverageMeter()
    
    # Use tqdm for progress bar
    pbar = tqdm(dataloader, desc=f'Epoch {epoch + 1} [Train]')
    
    for batch_idx, batch in enumerate(pbar):
        # Move data to device
        images = batch['image'].to(device, non_blocking=True)
        targets = batch['label'].to(device, non_blocking=True)
        
        # Mixed precision training
        with autocast(enabled=scaler is not None):
            # Forward pass
            outputs, _ = model(images)
            loss = criterion(outputs, targets)
        
        # Backward pass and optimize
        optimizer.zero_grad()
        
        if scaler is not None:
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            optimizer.step()
        
        # Update metrics
        acc1 = accuracy(outputs, targets, topk=(1,))[0]
        losses.update(loss.item(), images.size(0))
        top1.update(acc1[0], images.size(0))
        
        # Update progress bar
        pbar.set_postfix({'loss': f'{losses.avg:.4f}', 'acc': f'{top1.avg:.2f}%'})
    
    logger.info(f'Train Epoch: {epoch + 1} | Loss: {losses.avg:.4f} | Acc: {top1.avg:.2f}%')
    
    return losses.avg, top1.avg


def validate(model, dataloader, criterion, device, epoch, logger):
    """Validate the model."""
    model.eval()
    
    losses = AverageMeter()
    top1 = AverageMeter()
    
    with torch.no_grad():
        pbar = tqdm(dataloader, desc=f'Epoch {epoch + 1} [Val]')
        
        for batch_idx, batch in enumerate(pbar):
            # Move data to device
            images = batch['image'].to(device)
            targets = batch['label'].to(device)
            
            # Forward pass
            outputs, _ = model(images)
            loss = criterion(outputs, targets)
            
            # Update metrics
            acc1 = accuracy(outputs, targets, topk=(1,))[0]
            losses.update(loss.item(), images.size(0))
            top1.update(acc1[0], images.size(0))
            
            # Update progress bar
            pbar.set_postfix({'loss': f'{losses.avg:.4f}', 'acc': f'{top1.avg:.2f}%'})
    
    logger.info(f'Val Epoch: {epoch + 1} | Loss: {losses.avg:.4f} | Acc: {top1.avg:.2f}%')
    
    return losses.avg, top1.avg


def save_checkpoint(state, is_best, save_dir, filename='checkpoint.pth'):
    """Save model checkpoint."""
    if not os.path.exists(save_dir):
        os.makedirs(save_dir)
    
    # Save checkpoint
    checkpoint_path = os.path.join(save_dir, filename)
    torch.save(state, checkpoint_path)
    
    # Save best model
    if is_best:
        best_path = os.path.join(save_dir, 'model_best.pth')
        torch.save(state, best_path)


def main():
    # Parse arguments
    args = parse_args()
    
    # Setup environment
    device, logger = setup_environment(args)
    
    # Log arguments
    logger.info('Arguments:')
    for arg in vars(args):
        logger.info(f'  {arg}: {getattr(args, arg)}')
    
    # Create model and training components
    model, criterion, optimizer, scheduler, early_stopping = create_model(args, device)
    
    # Mixed precision training
    scaler = GradScaler() if torch.cuda.is_available() else None
    
    # Load data with class weights for imbalanced datasets
    train_loader, val_loader, class_weights = get_dataloaders(
        data_dir=args.data_dir,
        dataset=args.dataset,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        balance_classes=True
    )
    
    # Training loop
    best_acc = 0.0
    history = defaultdict(list)
    
    # Learning rate warmup
    warmup_epochs = 5
    warmup_factor = 1.0 / 1000
    warmup_scheduler = None
    
    if scaler is not None:
        warmup_scheduler = torch.optim.lr_scheduler.LinearLR(
            optimizer, 
            start_factor=warmup_factor,
            total_iters=len(train_loader) * warmup_epochs
        )
    
    for epoch in range(args.epochs):
        # Train for one epoch
        train_loss, train_acc = train_epoch(
            model, train_loader, criterion, optimizer, 
            device, epoch, logger, scaler
        )
        
        # Validate
        val_loss, val_acc = validate(
            model, val_loader, criterion, device, epoch, logger
        )
        
        # Update learning rate
        if warmup_scheduler is not None and epoch < warmup_epochs:
            warmup_scheduler.step()
        elif scheduler is not None:
            scheduler.step(val_acc)
        
        # Track history
        history['train_loss'].append(train_loss)
        history['train_acc'].append(train_acc)
        history['val_loss'].append(val_loss)
        history['val_acc'].append(val_acc)
        
        # Save checkpoint
        is_best = val_acc > best_acc
        best_acc = max(val_acc, best_acc)
        
        save_checkpoint({
            'epoch': epoch + 1,
            'state_dict': model.state_dict(),
            'best_acc': best_acc,
            'optimizer': optimizer.state_dict(),
            'scheduler': scheduler.state_dict() if scheduler else None,
            'history': history,
        }, is_best, args.save_dir)
        
        # Log learning rate
        current_lr = optimizer.param_groups[0]['lr']
        logger.info(f'Current learning rate: {current_lr:.6f}')
        
        # Early stopping
        if early_stopping is not None:
            early_stopping(val_loss, model)
            if early_stopping.early_stop:
                logger.info('Early stopping')
                break
    
    logger.info(f'Best validation accuracy: {best_acc:.2f}%')
    logger.info('Training completed!')


if __name__ == '__main__':
    main()
