# scripts/evaluate.py
import os
import argparse
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm
import numpy as np
import json

from config.model_config import ModelConfig
from models.vla_model import VLAModel
from data.vla_dataset import VLADataset
from utils.evaluation_utils import compute_metrics

def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate 3D-VLA for Action Prediction")
    parser.add_argument("--model_path", type=str, required=True, 
                       help="Path to trained model checkpoint")
    parser.add_argument("--data_root", type=str, required=True,
                       help="Path to CALVIN debug dataset")
    parser.add_argument("--output_dir", type=str, required=True,
                       help="Output directory for results")
    parser.add_argument("--batch_size", type=int, default=2,
                       help="Batch size for evaluation (reduce if OOM)")
    parser.add_argument("--fp16", action="store_true",
                       help="Use mixed precision evaluation")

    return parser.parse_args()

def main():
    args = parse_args()
    
    # Setup output directory
    os.makedirs(args.output_dir, exist_ok=True)
    
    # Load dataset - CALVIN debug specific
    eval_dataset = VLADataset(
        data_root=args.data_root,
        task_types=["action_prediction"],  # Force action prediction only
        split="validation"
    )
    
    # Create data loader with reduced workers
    eval_dataloader = DataLoader(
        eval_dataset,
        batch_size=args.batch_size,
        num_workers=2,  # Reduced from 4 for stability
        pin_memory=True
    )
    
    # Initialize model
    model = VLAModel(ModelConfig()).eval()
    model.load_state_dict(torch.load(args.model_path))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    
    # Evaluation metrics storage
    results = {
        "action_prediction": {
            "losses": {"action_loss": []},
            "metrics": {"l2_error": [], "success_rate": []}
        }
    }
    
    # Evaluation loop
    with torch.no_grad():
        for batch in tqdm(eval_dataloader, desc="Evaluating"):
            # Move data to device
            rgb = batch["rgb"].to(device)
            instruction = batch["instruction"]
            target_actions = batch["action"].to(device)
            
            # Mixed precision evaluation
            with torch.cuda.amp.autocast(enabled=args.fp16):
                outputs = model({
                    "rgb": rgb,
                    "instruction": instruction,
                    "action": target_actions
                })
            
            # Store losses
            results["action_prediction"]["losses"]["action_loss"].append(
                outputs["losses"]["action_loss"].item()
            )
            
            # Calculate metrics
            metrics = compute_metrics(
                outputs["predicted_actions"].detach().cpu(),
                target_actions.cpu(),
                "action"
            )
            
            for k in metrics:
                results["action_prediction"]["metrics"][k].append(metrics[k])
    
    # Calculate averages
    final_results = {
        "action_prediction": {
            "losses": {
                k: np.mean(v) for k, v in results["action_prediction"]["losses"].items()
            },
            "metrics": {
                k: np.mean(v) for k, v in results["action_prediction"]["metrics"].items()
            }
        }
    }
    
    # Save results
    output_path = os.path.join(args.output_dir, "action_evaluation.json")
    with open(output_path, "w") as f:
        json.dump(final_results, f, indent=2)
        
    print(f"Action prediction evaluation saved to {output_path}")

if __name__ == "__main__":
    main()
