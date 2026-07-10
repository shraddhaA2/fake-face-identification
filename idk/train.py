import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.cuda.amp import GradScaler, autocast
from torch.optim.lr_scheduler import ReduceLROnPlateau
import numpy as np
from tqdm import tqdm
import logging
import time
from datetime import datetime
from pathlib import Path

from src.models.deepfake_detector import build_model
from src.data.dataloader import get_dataloaders
from src.utils.metrics import AverageMeter, accuracy, f1_score, save_checkpoint
from config import cfg

# Set up logging
def setup_logging(log_dir):
    os.makedirs(log_dir, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_file = os.path.join(log_dir, f'training_{timestamp}.log')
    
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(levelname)s - %(message)s',
        handlers=[
            logging.FileHandler(log_file),
            logging.StreamHandler()
        ]
    )
    return logging.getLogger(__name__)

class Trainer:
    def __init__(self, model, train_loader, val_loader, criterion, optimizer, device, cfg):
        self.model = model
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.criterion = criterion
        self.optimizer = optimizer
        self.device = device
        self.cfg = cfg
        
        # Learning rate scheduler
        self.scheduler = ReduceLROnPlateau(
            optimizer, 
            mode='max',
            patience=cfg.lr_patience,
            factor=cfg.lr_factor,
            min_lr=cfg.min_lr
        )
        
        # Mixed precision training
        self.scaler = GradScaler()
        
        # Track best validation accuracy
        self.best_val_acc = 0.0
        
    def train_epoch(self, epoch):
        """Train for one epoch."""
        self.model.train()
        
        batch_time = AverageMeter()
        data_time = AverageMeter()
        losses = AverageMeter()
        top1 = AverageMeter()
        top5 = AverageMeter()
        
        end = time.time()
        
        for i, batch in enumerate(tqdm(self.train_loader, desc=f'Epoch {epoch + 1}/{self.cfg.epochs}')):
            # Measure data loading time
            data_time.update(time.time() - end)
            
            inputs = batch['image'].to(self.device, non_blocking=True)
            targets = batch['label'].to(self.device, non_blocking=True)
            
            # Zero the parameter gradients
            self.optimizer.zero_grad()
            
            # Forward + backward + optimize with mixed precision
            with autocast():
                outputs, _ = self.model(inputs)
                loss = self.criterion(outputs, targets)
            
            # Scale loss and backpropagate
            self.scaler.scale(loss).backward()
            
            # Gradient clipping
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
            
            # Optimizer step
            self.scaler.step(self.optimizer)
            self.scaler.update()
            
            # Measure accuracy and record loss
            prec1, prec5 = accuracy(outputs, targets, topk=(1, 2))
            losses.update(loss.item(), inputs.size(0))
            top1.update(prec1[0], inputs.size(0))
            top5.update(prec5[0], inputs.size(0))
            
            # Measure elapsed time
            batch_time.update(time.time() - end)
            end = time.time()
            
            # Log progress
            if i % self.cfg.log_freq == 0:
                logger.info(
                    f'Epoch: [{epoch}][{i}/{len(self.train_loader)}]\t'
                    f'Time {batch_time.val:.3f} ({batch_time.avg:.3f})\t'
                    f'Data {data_time.val:.3f} ({data_time.avg:.3f})\t'
                    f'Loss {losses.val:.4f} ({losses.avg:.4f})\t'
                    f'Prec@1 {top1.val:.3f} ({top1.avg:.3f})\t'
                    f'Prec@5 {top5.val:.3f} ({top5.avg:.3f})'
                )
        
        return losses.avg, top1.avg
    
    def validate(self):
        """Run validation."""
        self.model.eval()
        
        losses = AverageMeter()
        top1 = AverageMeter()
        top5 = AverageMeter()
        
        with torch.no_grad():
            for batch in tqdm(self.val_loader, desc='Validation'):
                inputs = batch['image'].to(self.device, non_blocking=True)
                targets = batch['label'].to(self.device, non_blocking=True)
                
                # Compute output
                with autocast():
                    outputs, _ = self.model(inputs)
                    loss = self.criterion(outputs, targets)
                
                # Measure accuracy and record loss
                prec1, prec5 = accuracy(outputs, targets, topk=(1, 2))
                losses.update(loss.item(), inputs.size(0))
                top1.update(prec1[0], inputs.size(0))
                top5.update(prec5[0], inputs.size(0))
        
        logger.info(f' * Val Loss {losses.avg:.3f} Prec@1 {top1.avg:.3f} Prec@5 {top5.avg:.3f}')
        return losses.avg, top1.avg

def main():
    # Set up device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    logger.info(f'Using device: {device}')
    
    # Create model
    model = build_model(
        model_name='deepfake_detector',
        content_backbone=cfg.backbone,
        content_pretrained=cfg.pretrained,
        num_classes=cfg.num_classes
    ).to(device)
    
    # Create data loaders
    train_loader, val_loader, _ = get_dataloaders(cfg)
    
    # Define loss function and optimizer
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.AdamW(
        model.parameters(),
        lr=cfg.lr,
        weight_decay=cfg.weight_decay
    )
    
    # Create trainer
    trainer = Trainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        criterion=criterion,
        optimizer=optimizer,
        device=device,
        cfg=cfg
    )
    
    # Training loop
    for epoch in range(cfg.epochs):
        # Train for one epoch
        train_loss, train_acc = trainer.train_epoch(epoch)
        
        # Evaluate on validation set
        val_loss, val_acc = trainer.validate()
        
        # Update learning rate
        trainer.scheduler.step(val_acc)
        
        # Save checkpoint
        is_best = val_acc > trainer.best_val_acc
        trainer.best_val_acc = max(val_acc, trainer.best_val_acc)
        
        save_checkpoint({
            'epoch': epoch + 1,
            'state_dict': model.state_dict(),
            'best_val_acc': trainer.best_val_acc,
            'optimizer': optimizer.state_dict(),
            'scheduler': trainer.scheduler.state_dict(),
        }, is_best, filename=os.path.join(cfg.save_dir, 'checkpoint.pth.tar'))
        
        logger.info(f'Best Val Acc: {trainer.best_val_acc:.3f}%')
        
        # Early stopping
        if epoch - trainer.scheduler.last_epoch > cfg.early_stop_patience:
            logger.info(f'Early stopping at epoch {epoch}')
            break

if __name__ == '__main__':
    # Set up logging
    logger = setup_logging(cfg.log_dir)
    logger.info('Starting training...')
    logger.info(f'Configuration: {cfg}')
    
    # Set random seeds for reproducibility
    torch.manual_seed(42)
    np.random.seed(42)
    
    # Start training
    main()
