# utils/training_utils.py
import random
import numpy as np
import torch
from torch.optim.lr_scheduler import LambdaLR

def set_seed(seed):
    """Set deterministic seeds for reproducibility on consumer hardware"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        # For deterministic CUDA operations
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False

def get_linear_schedule_with_warmup(optimizer, num_warmup_steps, num_training_steps, last_epoch=-1):
    """
    CALVIN-optimized learning rate scheduler:
    - Shorter warmup period (10% of total steps)
    - Linear decay adapted for small batch sizes
    """
    def lr_lambda(current_step):
        # Reduced warmup phase for faster convergence
        if current_step < num_warmup_steps:
            return float(current_step) / float(max(1, num_warmup_steps))
        
        # Gradual decay for stability on small datasets
        progress = float(current_step - num_warmup_steps) / float(max(1, num_training_steps - num_warmup_steps))
        return max(0.05, 1.0 - progress)  # Keep 5% of initial LR at end
    
    return LambdaLR(optimizer, lr_lambda, last_epoch)
