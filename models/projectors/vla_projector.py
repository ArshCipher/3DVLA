# models/projectors/vla_projector.py
import torch
import torch.nn as nn

class VLAProjector(nn.Module):
    def __init__(self, config):
        super(VLAProjector, self).__init__()
        self.config = config
        
        # Simplified projector for action prediction
        self.action_projector = nn.Sequential(
            nn.Linear(config.projector_dim, 256),
            nn.ReLU(),
            nn.Linear(256, 7)  # Directly predict 7D actions
        )
        
    def forward(self, llm_features):
        """Direct action prediction from LLM features"""
        # Average pooling over sequence length
        x = llm_features.mean(dim=1)
        return self.action_projector(x)
