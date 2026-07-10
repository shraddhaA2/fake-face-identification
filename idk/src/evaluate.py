import os
import argparse
import json
import numpy as np
import matplotlib.pyplot as plt
from tqdm import tqdm

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from sklearn.metrics import (
    accuracy_score, precision_recall_fscore_support,
    roc_auc_score, roc_curve, auc, confusion_matrix, ConfusionMatrixDisplay
)

from data.dataset import get_dataloaders
from models.deepfake_detector import build_model
from utils.metrics import AverageMeter
from utils.logger import setup_logger


def parse_args():
    parser = argparse.ArgumentParser(description='Evaluate DeepFake Detection Model')
    
    # Model parameters
    parser.add_argument('--model_path', type=str, required=True,
                        help='Path to the trained model checkpoint')
    parser.add_argument('--model', type=str, default='deepfake_detector',
                        help='Model architecture')
    
    # Dataset parameters
    parser.add_argument('--data_dir', type=str, required=True,
                        help='Path to dataset directory')
    parser.add_argument('--batch_size', type=int, default=32,
                        help='Batch size for evaluation')
    
    # Output parameters
    parser.add_argument('--output_dir', type=str, default='results',
                        help='Directory to save evaluation results')
    
    # Misc
    parser.add_argument('--num_workers', type=int, default=4,
                        help='Number of workers for data loading')
    parser.add_argument('--gpu', type=int, default=0,
                        help='GPU ID (default: 0)')
    
    return parser.parse_args()


def load_model(model_path, model_name='deepfake_detector', device='cuda'):
    """Load trained model from checkpoint."""
    # Load checkpoint
    checkpoint = torch.load(model_path, map_location=device)
    
    # Get model arguments
    if 'args' in checkpoint:
        args = checkpoint['args']
        if hasattr(args, 'model'):
            model_name = args.model
    
    # Create model
    model = build_model(
        model_name=model_name,
        num_classes=checkpoint.get('num_classes', 2)
    )
    
    # Load state dict
    if isinstance(checkpoint, dict) and 'state_dict' in checkpoint:
        state_dict = checkpoint['state_dict']
    else:
        state_dict = checkpoint
    
    # Handle DataParallel and DistributedDataParallel
    if all(k.startswith('module.') for k in state_dict):
        state_dict = {k[7:]: v for k, v in state_dict.items()}
    
    # Load state dict
    model.load_state_dict(state_dict)
    model = model.to(device)
    model.eval()
    
    return model, checkpoint.get('args', None)


def evaluate_model(model, dataloader, device, output_dir=None):
    """Evaluate model on the given dataloader."""
    # Initialize metrics
    losses = AverageMeter()
    all_preds = []
    all_targets = []
    all_probs = []
    
    # Criterion
    criterion = nn.CrossEntropyLoss()
    
    # Disable gradient computation
    with torch.no_grad():
        pbar = tqdm(dataloader, desc='Evaluating')
        
        for batch in pbar:
            # Move data to device
            images = batch['image'].to(device)
            targets = batch['label'].to(device)
            
            # Forward pass
            outputs, _ = model(images)
            loss = criterion(outputs, targets)
            
            # Get predictions and probabilities
            _, preds = torch.max(outputs, 1)
            probs = torch.softmax(outputs, dim=1)
            
            # Update metrics
            losses.update(loss.item(), images.size(0))
            all_preds.extend(preds.cpu().numpy())
            all_targets.extend(targets.cpu().numpy())
            all_probs.extend(probs.cpu().numpy())
            
            # Update progress bar
            pbar.set_postfix({'loss': f'{losses.avg:.4f}'})
    
    # Convert to numpy arrays
    all_preds = np.array(all_preds)
    all_targets = np.array(all_targets)
    all_probs = np.array(all_probs)
    
    # Calculate metrics
    accuracy = accuracy_score(all_targets, all_preds)
    precision, recall, f1, _ = precision_recall_fscore_support(
        all_targets, all_preds, average='binary', zero_division=0
    )
    
    # Calculate ROC AUC
    if all_probs.shape[1] > 1:
        roc_auc = roc_auc_score(all_targets, all_probs[:, 1])
        fpr, tpr, _ = roc_curve(all_targets, all_probs[:, 1])
    else:
        roc_auc = roc_auc_score(all_targets, all_probs)
        fpr, tpr, _ = roc_curve(all_targets, all_probs)
    
    # Create metrics dictionary
    metrics = {
        'loss': losses.avg,
        'accuracy': accuracy,
        'precision': precision,
        'recall': recall,
        'f1_score': f1,
        'roc_auc': roc_auc,
        'fpr': fpr.tolist(),
        'tpr': tpr.tolist()
    }
    
    # Save results if output directory is provided
    if output_dir is not None:
        os.makedirs(output_dir, exist_ok=True)
        
        # Save metrics
        with open(os.path.join(output_dir, 'metrics.json'), 'w') as f:
            json.dump(metrics, f, indent=2)
        
        # Plot ROC curve
        plt.figure(figsize=(8, 6))
        plt.plot(fpr, tpr, label=f'ROC curve (AUC = {roc_auc:.4f})')
        plt.plot([0, 1], [0, 1], 'k--')
        plt.xlim([0.0, 1.0])
        plt.ylim([0.0, 1.05])
        plt.xlabel('False Positive Rate')
        plt.ylabel('True Positive Rate')
        plt.title('Receiver Operating Characteristic (ROC)')
        plt.legend(loc='lower right')
        plt.savefig(os.path.join(output_dir, 'roc_curve.png'))
        plt.close()
        
        # Plot confusion matrix
        cm = confusion_matrix(all_targets, all_preds)
        disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=['Real', 'Fake'])
        disp.plot(cmap=plt.cm.Blues)
        plt.title('Confusion Matrix')
        plt.savefig(os.path.join(output_dir, 'confusion_matrix.png'))
        plt.close()
        
        # Save predictions
        np.savez(
            os.path.join(output_dir, 'predictions.npz'),
            targets=all_targets,
            preds=all_preds,
            probs=all_probs
        )
    
    return metrics


def main():
    # Parse arguments
    args = parse_args()
    
    # Set device
    device = torch.device(f'cuda:{args.gpu}' if torch.cuda.is_available() else 'cpu')
    
    # Setup output directory
    os.makedirs(args.output_dir, exist_ok=True)
    
    # Setup logger
    logger = setup_logger('evaluate', os.path.join(args.output_dir, 'evaluate.log'))
    
    # Log arguments
    logger.info('Arguments:')
    for arg in vars(args):
        logger.info(f'  {arg}: {getattr(args, arg)}')
    
    # Load model
    logger.info(f'Loading model from {args.model_path}...')
    model, _ = load_model(args.model_path, args.model, device)
    logger.info(f'Model loaded successfully')
    
    # Create data loaders
    logger.info('Loading data...')
    _, _, test_loader = get_dataloaders(
        data_dir=args.data_dir,
        batch_size=args.batch_size,
        num_workers=args.num_workers
    )
    
    # Evaluate model
    logger.info('Starting evaluation...')
    metrics = evaluate_model(model, test_loader, device, args.output_dir)
    
    # Log metrics
    logger.info('\nEvaluation Results:')
    logger.info(f'Loss: {metrics["loss"]:.4f}')
    logger.info(f'Accuracy: {metrics["accuracy"]:.4f}')
    logger.info(f'Precision: {metrics["precision"]:.4f}')
    logger.info(f'Recall: {metrics["recall"]:.4f}')
    logger.info(f'F1 Score: {metrics["f1_score"]:.4f}')
    logger.info(f'ROC AUC: {metrics["roc_auc"]:.4f}')
    
    # Save metrics
    with open(os.path.join(args.output_dir, 'evaluation_metrics.txt'), 'w') as f:
        f.write('Evaluation Results:\n')
        f.write('=' * 50 + '\n')
        f.write(f'Loss: {metrics["loss"]:.4f}\n')
        f.write(f'Accuracy: {metrics["accuracy"]:.4f}\n')
        f.write(f'Precision: {metrics["precision"]:.4f}\n')
        f.write(f'Recall: {metrics["recall"]:.4f}\n')
        f.write(f'F1 Score: {metrics["f1_score"]:.4f}\n')
        f.write(f'ROC AUC: {metrics["roc_auc"]:.4f}\n')
    
    logger.info(f'Evaluation completed. Results saved to {args.output_dir}')


if __name__ == '__main__':
    main()
