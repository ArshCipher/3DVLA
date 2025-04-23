# scripts/inference.py
import os
import argparse
import torch
import numpy as np
from PIL import Image
from tqdm import tqdm

from config.model_config import ModelConfig
from models.vla_model import VLAModel

def parse_args():
    parser = argparse.ArgumentParser(description="Run 3D-VLA Action Prediction")
    parser.add_argument("--model_path", required=True, help="Path to trained model checkpoint")
    parser.add_argument("--image_path", required=True, help="Path to input RGB image (128x128)")
    parser.add_argument("--instruction", required=True, help="Text instruction for the robot")
    parser.add_argument("--output_dir", required=True, help="Directory to save results")
    return parser.parse_args()

def main():
    args = parse_args()
    os.makedirs(args.output_dir, exist_ok=True)

    # Load model with CALVIN-compatible config
    model = VLAModel(ModelConfig()).eval()
    model.load_state_dict(torch.load(args.model_path))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)

    # Load and preprocess CALVIN-style input
    image = Image.open(args.image_path).convert("RGB")
    image = image.resize((128, 128))  # CALVIN debug resolution
    rgb_tensor = torch.from_numpy(np.array(image)).permute(2,0,1).float() / 255.0
    rgb_tensor = rgb_tensor.unsqueeze(0).to(device)

    # Action prediction
    with torch.no_grad():
        actions = model.predict_actions(rgb_tensor, args.instruction)
    
    if actions is not None:
        # Convert to numpy array (batch_size=1)
        actions_np = actions[0].cpu().numpy()
        
        # Save raw actions
        np.save(os.path.join(args.output_dir, "actions.npy"), actions_np)
        
        # Create human-readable report
        with open(os.path.join(args.output_dir, "action_report.txt"), "w") as f:
            f.write(f"Instruction: {args.instruction}\n\n")
            f.write("Predicted 7D Action Vector:\n")
            f.write(f"Position (x,y,z): {actions_np[:3].tolist()}\n")
            f.write(f"Rotation (quat): {actions_np[3:7].tolist()}\n")
            f.write(f"Gripper State: {'Open' if actions_np[7] > 0.5 else 'Closed'}\n")
        
        print(f"Results saved to {args.output_dir}")

if __name__ == "__main__":
    main()
