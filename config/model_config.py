# config/model_config.py
from dataclasses import dataclass

@dataclass
class ModelConfig:
    """Configuration optimized for CALVIN debug dataset"""
    # Backbone configuration
    backbone_model: str = "Salesforce/blip2-flan-t5-xl"  # Corrected model name
    freeze_backbone: bool = True  # Freeze vision encoder
    
    # Disable diffusion models for action-only training
    image_diffusion_model: str = None
    pcd_diffusion_model: str = None
    freeze_diffusion: bool = True
    
    # Simplified projector
    projector_dim: int = 256  # Reduced from 768
    projector_layers: int = 1  # Down from 2
    projector_heads: int = 4  # Reduced from 8
    
    # Token configuration
    max_seq_length: int = 128  # Matches dataset config
    
    # Reduced token ranges
    location_token_range: int = 64  # Down from 256
    action_token_range: int = 64  # Down from 256
    
    # Training configuration
    lora_rank: int = 16  # Reduced from 32
    lora_alpha: int = 16  # Reduced from 32
    lora_dropout: float = 0.05  # Lower dropout
    
    # Optimization parameters
    learning_rate: float = 5e-5  # Lower learning rate
    weight_decay: float = 0.001  # Reduced regularization
    warmup_steps: int = 500  # Shorter warmup
    
    # Hardware optimization
    image_size: int = 128  # Matches dataset config
    batch_size: int = 2  # For 6-8GB GPUs
    gradient_accumulation_steps: int = 8  # Effective batch size 16
