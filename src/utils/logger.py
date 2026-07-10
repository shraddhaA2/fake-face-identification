import os
import sys
import logging
from logging.handlers import RotatingFileHandler
from typing import Optional, Dict, Any
import json
from datetime import datetime


def setup_logger(name: str, log_file: str = None, level: int = logging.INFO) -> logging.Logger:
    """
    Set up a logger with both file and console handlers.
    
    Args:
        name: Logger name
        log_file: Path to log file. If None, only console logging is used.
        level: Logging level (default: logging.INFO)
        
    Returns:
        Configured logger instance
    """
    # Create logger
    logger = logging.getLogger(name)
    logger.setLevel(level)
    
    # Create formatter
    formatter = logging.Formatter(
        '%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S'
    )
    
    # Add console handler
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setFormatter(formatter)
    logger.addHandler(console_handler)
    
    # Add file handler if log file is provided
    if log_file:
        # Create directory if it doesn't exist
        os.makedirs(os.path.dirname(os.path.abspath(log_file)), exist_ok=True)
        
        # Create rotating file handler
        file_handler = RotatingFileHandler(
            log_file, maxBytes=10*1024*1024, backupCount=5, encoding='utf-8'
        )
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)
    
    return logger


class ExperimentLogger:
    """
    Logger for experiment tracking and metrics logging.
    """
    
    def __init__(self, log_dir: str, experiment_name: str = None):
        """
        Initialize the experiment logger.
        
        Args:
            log_dir: Directory to save experiment logs
            experiment_name: Name of the experiment. If None, a timestamp will be used.
        """
        # Create experiment directory
        if experiment_name is None:
            experiment_name = f'exp_{datetime.now().strftime("%Y%m%d_%H%M%S")}'
        
        self.log_dir = os.path.join(log_dir, experiment_name)
        os.makedirs(self.log_dir, exist_ok=True)
        
        # Set up logger
        self.logger = setup_logger(
            name='experiment',
            log_file=os.path.join(self.log_dir, 'experiment.log'),
            level=logging.INFO
        )
        
        # Metrics file
        self.metrics_file = os.path.join(self.log_dir, 'metrics.json')
        self.metrics = {}
        
        # Log experiment start
        self.logger.info(f'Starting experiment: {experiment_name}')
        self.logger.info(f'Log directory: {self.log_dir}')
    
    def log_params(self, params: Dict[str, Any]):
        """
        Log experiment parameters.
        
        Args:
            params: Dictionary of parameters to log
        """
        # Save parameters to file
        params_file = os.path.join(self.log_dir, 'params.json')
        with open(params_file, 'w') as f:
            json.dump(params, f, indent=2)
        
        # Log parameters
        self.logger.info('Parameters:')
        for key, value in params.items():
            self.logger.info(f'  {key}: {value}')
    
    def log_metrics(self, metrics: Dict[str, Any], prefix: str = '', step: int = None):
        """
        Log metrics.
        
        Args:
            metrics: Dictionary of metrics to log
            prefix: Prefix to add to metric names
            step: Current step/epoch
        """
        # Format metric names with prefix if provided
        if prefix:
            metrics = {f'{prefix}_{k}': v for k, v in metrics.items()}
        
        # Add step if provided
        if step is not None:
            metrics['step'] = step
        
        # Update metrics dictionary
        if step not in self.metrics:
            self.metrics[step] = {}
        self.metrics[step].update(metrics)
        
        # Save metrics to file
        with open(self.metrics_file, 'w') as f:
            json.dump(self.metrics, f, indent=2)
        
        # Log metrics
        metrics_str = ', '.join([f'{k}: {v:.4f}' for k, v in metrics.items() 
                               if isinstance(v, (int, float))])
        self.logger.info(f'Metrics: {metrics_str}')
    
    def log_artifact(self, file_path: str, artifact_name: str = None):
        """
        Save an artifact (e.g., model checkpoint, visualization).
        
        Args:
            file_path: Path to the file to save as an artifact
            artifact_name: Name to give the artifact. If None, the base filename is used.
        """
        import shutil
        
        if artifact_name is None:
            artifact_name = os.path.basename(file_path)
        
        dest_path = os.path.join(self.log_dir, 'artifacts', artifact_name)
        os.makedirs(os.path.dirname(dest_path), exist_ok=True)
        
        # Copy file to artifacts directory
        shutil.copy2(file_path, dest_path)
        self.logger.info(f'Saved artifact: {artifact_name}')
    
    def log_figure(self, figure, figure_name: str, step: int = None):
        """
        Save a matplotlib figure.
        
        Args:
            figure: Matplotlib figure
            figure_name: Name of the figure file (without extension)
            step: Current step/epoch for versioning
        """
        import matplotlib.pyplot as plt
        
        # Create figures directory
        figures_dir = os.path.join(self.log_dir, 'figures')
        os.makedirs(figures_dir, exist_ok=True)
        
        # Add step to filename if provided
        if step is not None:
            figure_name = f'{figure_name}_step_{step}'
        
        # Save figure
        figure_path = os.path.join(figures_dir, f'{figure_name}.png')
        figure.savefig(figure_path, bbox_inches='tight')
        plt.close(figure)
        
        self.logger.info(f'Saved figure: {figure_name}.png')
    
    def log_message(self, message: str, level: str = 'info'):
        """
        Log a message.
        
        Args:
            message: Message to log
            level: Log level ('debug', 'info', 'warning', 'error', 'critical')
        """
        log_level = getattr(self.logger, level.lower(), logging.INFO)
        self.logger.log(log_level, message)


def log_experiment_metrics(
    metrics: Dict[str, Any],
    log_file: str,
    experiment_name: str = None,
    params: Dict[str, Any] = None
):
    """
    Log experiment metrics to a JSON file.
    
    Args:
        metrics: Dictionary of metrics to log
        log_file: Path to the log file
        experiment_name: Name of the experiment
        params: Dictionary of experiment parameters
    """
    # Create log entry
    entry = {
        'timestamp': datetime.now().isoformat(),
        'experiment': experiment_name,
        'metrics': metrics,
        'params': params or {}
    }
    
    # Create directory if it doesn't exist
    os.makedirs(os.path.dirname(os.path.abspath(log_file)), exist_ok=True)
    
    # Append to log file
    with open(log_file, 'a') as f:
        f.write(json.dumps(entry) + '\n')
