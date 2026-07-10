import numpy as np
import torch
import os
from typing import Optional, Union


class EarlyStopping:
    """Early stops the training if validation loss doesn't improve after a given patience."""
    
    def __init__(
        self, 
        patience: int = 7, 
        verbose: bool = False, 
        delta: float = 0,
        path: str = 'checkpoint.pt',
        trace_func=print,
        metric: str = 'loss',
        mode: str = 'min'
    ) -> None:
        """
        Args:
            patience (int): How long to wait after last time validation loss improved.
            verbose (bool): If True, prints a message for each validation loss improvement.
            delta (float): Minimum change in the monitored quantity to qualify as an improvement.
            path (str): Path for the checkpoint to be saved to.
            trace_func (function): Function to handle logging messages.
            metric (str): Metric to monitor ('loss' or 'accuracy').
            mode (str): One of 'min' or 'max'. In 'min' mode, training will stop when the quantity
                monitored has stopped decreasing; in 'max' mode it will stop when the quantity
                monitored has stopped increasing.
        """
        self.patience = patience
        self.verbose = verbose
        self.counter = 0
        self.best_score = None
        self.early_stop = False
        self.val_loss_min = np.Inf
        self.val_acc_max = 0
        self.delta = delta
        self.path = path
        self.trace_func = trace_func
        self.metric = metric.lower()
        self.mode = mode.lower()
        
        if self.mode not in ['min', 'max']:
            self.trace_func(f'EarlyStopping mode {self.mode} is unknown, fallback to min mode.')
            self.mode = 'min'
    
    def __call__(self, val_metric: float, model: torch.nn.Module):
        """
        Call this method when you want to check if training should stop.
        
        Args:
            val_metric (float): Current validation metric value (loss or accuracy).
            model: The model being trained.
            
        Returns:
            bool: True if training should stop, False otherwise.
        """
        if self.mode == 'min':
            score = -val_metric
        else:  # 'max'
            score = val_metric
        
        if self.best_score is None:
            self.best_score = score
            self.save_checkpoint(val_metric, model)
        elif score < self.best_score + self.delta:
            self.counter += 1
            if self.verbose:
                self.trace_func(f'EarlyStopping counter: {self.counter} out of {self.patience}')
            if self.counter >= self.patience:
                self.early_stop = True
        else:
            self.best_score = score
            self.save_checkpoint(val_metric, model)
            self.counter = 0
            
        return self.early_stop
    
    def save_checkpoint(self, val_metric: float, model: torch.nn.Module) -> None:
        """
        Saves model when validation metric improves.
        
        Args:
            val_metric (float): Current validation metric value.
            model: The model to save.
        ""
        if self.verbose:
            if self.mode == 'min':
                self.trace_func(f'Validation {self.metric} decreased ({self.val_loss_min:.6f} --> {val_metric:.6f}).  Saving model...')
            else:  # 'max'
                self.trace_func(f'Validation {self.metric} increased ({self.val_acc_max:.6f} --> {val_metric:.6f}).  Saving model...')
        
        # Create directory if it doesn't exist
        os.makedirs(os.path.dirname(self.path), exist_ok=True)
        
        # Save the model
        torch.save(model.state_dict(), self.path)
        
        # Update best metric value
        if self.mode == 'min':
            self.val_loss_min = val_metric
        else:  # 'max'
            self.val_acc_max = val_metric


class EarlyStoppingWithWarmup(EarlyStopping):
    """
    Early stopping with warmup period.
    
    This extends the basic EarlyStopping class to include a warmup period
    during which early stopping is not applied.
    """
    
    def __init__(self, warmup: int = 0, **kwargs) -> None:
        """
        Args:
            warmup (int): Number of epochs to wait before starting to monitor for early stopping.
            **kwargs: Additional arguments for the parent class.
        ""
        super().__init__(**kwargs)
        self.warmup = warmup
        self.epoch = 0
    
    def __call__(self, val_metric: float, model: torch.nn.Module):
        """
        Call this method when you want to check if training should stop.
        
        Args:
            val_metric (float): Current validation metric value.
            model: The model being trained.
            
        Returns:
            bool: True if training should stop, False otherwise.
        ""
        self.epoch += 1
        
        # Skip early stopping during warmup
        if self.epoch < self.warmup:
            return False
            
        return super().__call__(val_metric, model)


def create_early_stopping(
    patience: int = 10,
    metric: str = 'loss',
    mode: str = 'min',
    warmup: int = 0,
    **kwargs: Any
) -> EarlyStopping:
    """
    Factory function to create an early stopping instance.
    
    Args:
        patience: Number of epochs to wait before stopping after metric stops improving.
        metric: Metric to monitor ('loss' or 'accuracy').
        mode: One of 'min' or 'max'. In 'min' mode, training will stop when the quantity
            monitored has stopped decreasing; in 'max' mode it will stop when the quantity
            monitored has stopped increasing.
        warmup: Number of warmup epochs before starting to monitor for early stopping.
        **kwargs: Additional arguments for EarlyStopping.
        
    Returns:
        EarlyStopping: Configured early stopping instance.
    """
    if warmup > 0:
        return EarlyStoppingWithWarmup(
            patience=patience,
            metric=metric,
            mode=mode,
            warmup=warmup,
            **kwargs
        )
    else:
        return EarlyStopping(
            patience=patience,
            metric=metric,
            mode=mode,
            **kwargs
        )
