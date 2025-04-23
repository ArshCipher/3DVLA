# data/depth_estimator.py
import torch
import numpy as np
from PIL import Image
from transformers import DPTForDepthEstimation, DPTImageProcessor

class DepthEstimator:
    def __init__(self, device="cuda" if torch.cuda.is_available() else "cpu"):
        self.device = device
        # Use smaller model for CALVIN compatibility
        self.processor = DPTImageProcessor.from_pretrained("Intel/dpt-hybrid-midas")
        self.model = DPTForDepthEstimation.from_pretrained("Intel/dpt-hybrid-midas")
        
        # Optimization for CALVIN's 128x128 images
        self.model = self.model.to(self.device).half()  # Use half-precision
        self.model.eval()
        
    @torch.no_grad()
    def estimate_depth(self, image):
        """Lightweight depth estimation for CALVIN dataset"""
        # Convert to PIL if needed
        if isinstance(image, np.ndarray):
            image = Image.fromarray(image)
            
        # Resize to expected input size
        image = image.resize((384, 384))  # Optimal for hybrid-midas
        
        # Process with half-precision
        inputs = self.processor(images=image, return_tensors="pt").to(self.device).half()
        
        # Inference
        outputs = self.model(**inputs)
        prediction = torch.nn.functional.interpolate(
            outputs.predicted_depth.unsqueeze(1),
            size=image.size[::-1],
            mode="bicubic",
            align_corners=False,
        )
        
        # Normalize for CALVIN compatibility
        depth_map = prediction.squeeze().cpu().numpy()
        return (depth_map - depth_map.min()) / (depth_map.max() - depth_map.min())  # [0,1]
