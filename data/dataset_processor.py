# data/dataset_processor.py
import os
import json
import torch
import numpy as np
from PIL import Image
from tqdm import tqdm
import spacy
import gzip

from data.depth_estimator import DepthEstimator
from data.object_detector import ObjectDetector
from data.point_cloud_generator import PointCloudGenerator

class DatasetProcessor:
    def __init__(self, config, output_dir="processed_data"):
        self.config = config
        self.output_dir = os.path.join(output_dir, "calvin_debug")
        os.makedirs(self.output_dir, exist_ok=True)
        
        # Initialize components with reduced capabilities
        self.depth_estimator = DepthEstimator() if config.use_depth else None
        self.object_detector = ObjectDetector() if config.use_depth else None
        self.point_cloud_generator = PointCloudGenerator() if config.use_point_cloud else None
        self.nlp = spacy.load("en_core_web_sm")

    def process_dataset(self):
        """Process CALVIN debug dataset structure"""
        print("Processing CALVIN debug dataset...")
        
        # CALVIN-specific paths
        base_path = os.path.join(self.config.dataset_path, "training")
        episodes = [f for f in os.listdir(base_path) if f.startswith('episode')]
        
        metadata = []
        
        for episode in tqdm(episodes, desc="Processing episodes"):
            episode_path = os.path.join(base_path, episode)
            npz_path = os.path.join(episode_path, "observations.npz")
            
            if not os.path.exists(npz_path):
                continue
                
            # Load CALVIN's compressed data
            with gzip.GzipFile(npz_path, 'r') as f:
                data = np.load(f)
                
            # Process each frame in the episode
            for frame_idx in range(len(data["rgb_obs"])):
                # Extract RGB (CALVIN uses 'rgb_static' camera)
                rgb = data["rgb_obs"]["rgb_static"][frame_idx]
                rgb = Image.fromarray(rgb).resize((self.config.image_size, self.config.image_size))
                
                # Save RGB
                frame_id = f"{episode}_frame{frame_idx:03d}"
                rgb_path = os.path.join(self.output_dir, f"{frame_id}_rgb.png")
                rgb.save(rgb_path)
                
                # Process depth if enabled
                depth_path = None
                if self.config.use_depth and self.depth_estimator:
                    depth_map = self.depth_estimator.estimate_depth(rgb)
                    depth_path = os.path.join(self.output_dir, f"{frame_id}_depth.png")
                    Image.fromarray((depth_map * 255).astype(np.uint8)).save(depth_path)
                
                # Process point cloud if enabled
                pcd_path = None
                if self.config.use_point_cloud and depth_path:
                    pcd = self.point_cloud_generator.rgbd_to_point_cloud(
                        np.array(rgb), depth_map * 255
                    )
                    pcd_path = os.path.join(self.output_dir, f"{frame_id}_pcd.ply")
                    self.point_cloud_generator.save_point_cloud(pcd, pcd_path)
                
                # Extract action (7-DoF from CALVIN)
                action = data["actions"][frame_idx].tolist() if "actions" in data else []
                
                # Simple instruction template for debug dataset
                instruction = f"Perform manipulation action {frame_idx}"
                
                # Create metadata entry
                metadata.append({
                    "id": frame_id,
                    "instruction": instruction,
                    "rgb_path": rgb_path,
                    "depth_path": depth_path,
                    "pcd_path": pcd_path,
                    "action": action
                })
        
        # Save aggregated metadata
        with open(os.path.join(self.output_dir, "metadata.json"), 'w') as f:
            json.dump(metadata, f, indent=2)
            
        print(f"Processed {len(metadata)} samples from CALVIN debug dataset")
        return metadata
