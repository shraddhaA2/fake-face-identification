import os
import torch
import numpy as np
from typing import List, Dict, Any, Optional, Union, Tuple


class AverageMeter:
    """Computes and stores the average and current value"""
    
    def __init__(self):
        self.reset()
    
    def reset(self):
        self.val = 0
        self.avg = 0
        self.sum = 0
        self.count = 0
    
    def update(self, val: float, n: int = 1):
        self.val = val
        self.sum += val * n
        self.count += n
        self.avg = self.sum / self.count if self.count != 0 else 0


def accuracy(output: torch.Tensor, target: torch.Tensor, topk: tuple = (1,)) -> List[torch.Tensor]:
    """Computes the accuracy over the k top predictions for the specified values of k"""
    with torch.no_grad():
        maxk = max(topk)
        batch_size = target.size(0)

        _, pred = output.topk(maxk, 1, True, True)
        pred = pred.t()
        correct = pred.eq(target.view(1, -1).expand_as(pred))

        res = []
        for k in topk:
            correct_k = correct[:k].reshape(-1).float().sum(0, keepdim=True)
            res.append(correct_k.mul_(100.0 / batch_size))
        return res


def f1_score(output: torch.Tensor, target: torch.Tensor, average: str = 'binary') -> torch.Tensor:
    """
    Calculate F1 score for binary classification
    
    Args:
        output: Model output logits
        target: Ground truth labels (0 or 1)
        average: Averaging method ('binary', 'macro', 'micro')
        
    Returns:
        torch.Tensor: F1 score
    """
    assert average in ['binary', 'macro', 'micro'], "average must be one of 'binary', 'macro', 'micro'"
    
    with torch.no_grad():
        preds = torch.argmax(output, dim=1)
        tp = ((preds == 1) & (target == 1)).sum().float()
        fp = ((preds == 1) & (target == 0)).sum().float()
        fn = ((preds == 0) & (target == 1)).sum().float()
        
        precision = tp / (tp + fp + 1e-10)
        recall = tp / (tp + fn + 1e-10)
        
        f1 = 2 * (precision * recall) / (precision + recall + 1e-10)
        
        return f1.item()


def save_checkpoint(state: Dict[str, Any], is_best: bool, filename: str = 'checkpoint.pth.tar'):
    """
    Save model checkpoint
    
    Args:
        state: Model state dictionary
        is_best: Whether this is the best model so far
        filename: Checkpoint filename
    """
    torch.save(state, filename)
    if is_best:
        best_filename = os.path.join(os.path.dirname(filename), 'model_best.pth.tar')
        torch.save(state, best_filename)


def calculate_metrics(outputs: torch.Tensor, targets: torch.Tensor) -> Dict[str, float]:
    """Calculate various classification metrics"""
    _, preds = torch.max(outputs, 1)
    preds = preds.cpu().numpy()
    targets = targets.cpu().numpy()
    
    # Calculate metrics
    acc = (preds == targets).mean()
    
    # Handle binary classification
    if len(np.unique(targets)) == 2:
        precision, recall, f1, _ = precision_recall_fscore_support(
            targets, preds, average='binary', zero_division=0
        )
        roc_auc = roc_auc_score(targets, outputs[:, 1].cpu().numpy())
    else:
        precision, recall, f1, _ = precision_recall_fscore_support(
            targets, preds, average='weighted', zero_division=0
        )
        roc_auc = roc_auc_score(
            targets, outputs.cpu().numpy(), 
            multi_class='ovr', average='weighted'
        )
    
    return {
        'accuracy': acc,
        'precision': precision,
        'recall': recall,
        'f1_score': f1,
        'roc_auc': roc_auc
    }


def compute_eer(y_true: np.ndarray, y_score: np.ndarray) -> float:
    """
    Compute Equal Error Rate (EER)
    
    Args:
        y_true: Ground truth labels (0 or 1)
        y_score: Predicted scores (higher means more likely to be positive)
        
    Returns:
        float: Equal Error Rate
    """
    from scipy.optimize import brentq
    from scipy.interpolate import interp1d
    from sklearn.metrics import roc_curve
    
    fpr, tpr, thresholds = roc_curve(y_true, y_score, pos_label=1)
    
    # Compute EER
    eer = brentq(lambda x: 1. - x - interp1d(fpr, tpr)(x), 0., 1.)
    
    return float(eer)


def compute_apcer_bpcer(y_true: np.ndarray, y_score: np.ndarray, threshold: float) -> tuple:
    """
    Compute Attack Presentation Classification Error Rate (APCER) and
    Bona Fide Presentation Classification Error Rate (BPCER)
    
    Args:
        y_true: Ground truth labels (0: bona fide, 1: attack)
        y_score: Predicted scores (higher means more likely to be attack)
        threshold: Decision threshold
        
    Returns:
        tuple: (apcer, bpcer)
    """
    # Predict using threshold
    y_pred = (y_score >= threshold).astype(int)
    
    # Calculate false negative rate (FNR) = APCER
    fn = ((y_pred == 0) & (y_true == 1)).sum()
    apcer = fn / (y_true == 1).sum() if (y_true == 1).sum() > 0 else 0.0
    
    # Calculate false positive rate (FPR) = BPCER
    fp = ((y_pred == 1) & (y_true == 0)).sum()
    bpcer = fp / (y_true == 0).sum() if (y_true == 0).sum() > 0 else 0.0
    
    return float(apcer), float(bpcer)


def compute_metrics(
    outputs: torch.Tensor, 
    targets: torch.Tensor, 
    threshold: Optional[float] = None
) -> Dict[str, Any]:
    """
    Compute comprehensive set of metrics for binary classification
    
    Args:
        outputs: Model outputs (logits or probabilities)
        targets: Ground truth labels (0 or 1)
        threshold: Decision threshold (if None, use 0.5 for probabilities)
        
    Returns:
        dict: Dictionary containing various metrics
    """
    # Convert to numpy
    if isinstance(outputs, torch.Tensor):
        outputs = outputs.detach().cpu().numpy()
    if isinstance(targets, torch.Tensor):
        targets = targets.detach().cpu().numpy()
    
    # Get probabilities (assume outputs are logits if not in [0,1])
    if len(outputs.shape) == 1 or outputs.shape[1] == 1:
        probs = 1 / (1 + np.exp(-outputs.reshape(-1)))
    else:
        probs = np.exp(outputs) / np.exp(outputs).sum(axis=1, keepdims=True)
        probs = probs[:, 1]  # Take probability of positive class
    
    # Determine threshold
    if threshold is None:
        threshold = 0.5
    
    # Calculate metrics
    preds = (probs >= threshold).astype(int)
    acc = accuracy_score(targets, preds)
    precision, recall, f1, _ = precision_recall_fscore_support(
        targets, preds, average='binary', zero_division=0
    )
    roc_auc = roc_auc_score(targets, probs)
    ap = average_precision_score(targets, probs)
    eer = compute_eer(targets, probs)
    apcer, bpcer = compute_apcer_bpcer(targets, probs, threshold)
    
    # Confusion matrix
    tn, fp, fn, tp = confusion_matrix(targets, preds).ravel()
    
    return {
        'accuracy': float(acc),
        'precision': float(precision),
        'recall': float(recall),
        'f1_score': float(f1),
        'roc_auc': float(roc_auc),
        'average_precision': float(ap),
        'eer': float(eer),
        'apcer': float(apcer),
        'bpcer': float(bpcer),
        'confusion_matrix': {
            'true_negative': int(tn),
            'false_positive': int(fp),
            'false_negative': int(fn),
            'true_positive': int(tp)
        },
        'threshold': float(threshold)
    }
