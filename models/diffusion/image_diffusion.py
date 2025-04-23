# models/diffusion/image_diffusion.py
"""
DISABLED FOR CALVIN DEBUG IMPLEMENTATION - DIFFUSION MODELS NOT REQUIRED FOR ACTION PREDICTION

import torch
import torch.nn as nn
from diffusers import StableDiffusionImg2ImgPipeline, UNet2DConditionModel
from diffusers.loaders import AttnProcsLayers
from peft import LoraConfig, get_peft_model

class ImageDiffusionModel(nn.Module):
    def __init__(self, config, device="cuda"):
        super(ImageDiffusionModel, self).__init__()
        self.config = config
        self.device = device
        
        # Load diffusion model
        self.pipeline = StableDiffusionImg2ImgPipeline.from_pretrained(
            config.image_diffusion_model,
            torch_dtype=torch.float16 if "cuda" in device else torch.float32
        ).to(device)
        
        # Apply LoRA if not freezing
        if not config.freeze_diffusion:
            self.apply_lora()
        else:
            # Freeze diffusion model
            for param in self.pipeline.parameters():
                param.requires_grad = False
    
    def apply_lora(self):
        # Extract UNet
        unet = self.pipeline.unet
        
        # Set up LoRA config
        lora_config = LoraConfig(
            r=self.config.lora_rank,
            lora_alpha=self.config.lora_alpha,
            target_modules=["to_q", "to_k", "to_v", "to_out.0"],
            lora_dropout=self.config.lora_dropout,
            bias="none",
        )
        
        # Apply LoRA to UNet
        unet = get_peft_model(unet, lora_config)
        self.pipeline.unet = unet
    
    @torch.no_grad()
    def generate(self, prompt, init_image, strength=0.8, guidance_scale=7.5, num_inference_steps=50):
        # Generate image
        images = self.pipeline(
            prompt=prompt,
            image=init_image,
            strength=strength,
            guidance_scale=guidance_scale,
            num_inference_steps=num_inference_steps
        ).images[0]
        
        return images
        
    def forward(self, latents, encoder_hidden_states, timesteps):
        # Get UNet prediction
        unet_output = self.pipeline.unet(
            latents, 
            timesteps, 
            encoder_hidden_states=encoder_hidden_states
        ).sample
        
        return unet_output
"""

