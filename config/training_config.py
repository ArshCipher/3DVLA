# config/training_config.py
from dataclasses import dataclass, field
from typing import List

@dataclass
class TrainingConfig:
    """Configuration optimized for CALVIN debug dataset"""
    # Data parameters
    data_root: str = "./data/calvin_debug"
    output_dir: str = "./checkpoints"
    task_types: List[str] = field(default_factory=lambda: ["action_prediction"])  # Fixed mutable default
    
    # Training parameters
    num_epochs: int = 15
    batch_size: int = 2
    learning_rate: float = 5e-5
    weight_decay: float = 0.001
    warmup_steps: int = 500
    gradient_accumulation_steps: int = 8
    
    # Optimizer parameters
    adam_beta1: float = 0.9
    adam_beta2: float = 0.999
    adam_epsilon: float = 1e-8
    
    # Training stages
    diffusion_stage: bool = False
    lm_stage: bool = True
    alignment_stage: bool = False
    
    # Evaluation parameters
    eval_steps: int = 500
    save_steps: int = 1000
    
    # Logging parameters
    logging_steps: int = 50
    
    # Hardware settings
    local_rank: int = -1
    fp16: bool = True
    gradient_checkpointing: bool = True
