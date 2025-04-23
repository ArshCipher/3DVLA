# models/diffusion/pcd_diffusion.py
"""
DISABLED FOR CALVIN DEBUG IMPLEMENTATION - POINT CLOUD GENERATION NOT REQUIRED

import torch
import torch.nn as nn
import numpy as np
from peft import LoraConfig, get_peft_model

class PointCloudDiffusionModel(nn.Module):
    def __init__(self, config, device="cuda"):
        super(PointCloudDiffusionModel, self).__init__()
        self.config = config
        self.device = device
        
        # Point cloud processing components
        self.point_encoder = nn.Sequential(
            nn.Linear(3, 128),
            nn.ReLU(),
            nn.Linear(128, 256),
            nn.ReLU(),
            nn.Linear(256, 512)
        )
        
        self.condition_encoder = nn.Sequential(
            nn.Linear(768, 512),
            nn.ReLU(),
            nn.Linear(512, 512)
        )
        
        self.time_encoder = nn.Sequential(
            nn.Linear(1, 128),
            nn.ReLU(),
            nn.Linear(128, 512)
        )
        
        self.decoder = nn.Sequential(
            nn.Linear(512 * 3, 1024),
            nn.ReLU(),
            nn.Linear(1024, 512),
            nn.ReLU(),
            nn.Linear(512, 256),
            nn.ReLU(),
            nn.Linear(256, 3)
        )
        
        if not config.freeze_diffusion:
            self.apply_lora()
    
    def apply_lora(self):
        lora_config = LoraConfig(
            r=self.config.lora_rank,
            lora_alpha=self.config.lora_alpha,
            target_modules=["0", "2", "4", "6"],
            lora_dropout=self.config.lora_dropout,
            bias="none",
        )
        
        self.decoder = get_peft_model(self.decoder, lora_config)
    
    def add_noise(self, x, t):
        noise = torch.randn_like(x)
        alpha = 1 - t.unsqueeze(-1).unsqueeze(-1)
        noisy_x = alpha * x + (1 - alpha) * noise
        return noisy_x, noise
    
    def forward(self, points, condition, timesteps):
        B, N, _ = points.shape
        point_features = self.point_encoder(points.reshape(B * N, -1)).reshape(B, N, -1)
        
        cond_features = self.condition_encoder(condition).unsqueeze(1).expand(-1, N, -1)
        time_features = self.time_encoder(timesteps.unsqueeze(-1)).unsqueeze(1).expand(-1, N, -1)
        
        features = torch.cat([point_features, cond_features, time_features], dim=-1)
        noise_pred = self.decoder(features.reshape(B * N, -1)).reshape(B, N, -1)
        
        return noise_pred
    
    @torch.no_grad()
    def sample(self, condition, num_points=1024, steps=50):
        B = condition.shape[0]
        device = condition.device
        
        points = torch.randn(B, num_points, 3, device=device)
        
        for i in range(steps - 1, -1, -1):
            t = torch.ones(B, device=device) * i / steps
            noise_pred = self.forward(points, condition, t)
            alpha = 1 - t.unsqueeze(-1).unsqueeze(-1)
            points = (points - (1 - alpha) * noise_pred) / alpha
            
            if i > 0:
                sigma = (1 - alpha) * 0.5
                points = points + sigma * torch.randn_like(points)
        
        return points
"""
