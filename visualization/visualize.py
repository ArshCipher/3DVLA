# visualization/visualize.py
import os
import numpy as np
from PIL import Image
import matplotlib.pyplot as plt

def visualize_action_prediction(rgb_path, actions, instruction, output_path):
    """Visualize action predictions for CALVIN debug dataset"""
    # Load and resize image
    img = Image.open(rgb_path).resize((256, 256))  # Upscale for visibility
    
    # Create figure
    fig = plt.figure(figsize=(12, 6))
    gs = fig.add_gridspec(2, 1, height_ratios=[3, 1])
    
    # Image subplot
    ax1 = fig.add_subplot(gs[0])
    ax1.imshow(img)
    ax1.set_title(f"Instruction: {instruction}", fontsize=10)
    ax1.axis('off')
    
    # Action subplot
    ax2 = fig.add_subplot(gs[1])
    
    # Convert 7D action to readable format
    action_text = []
    for i, act in enumerate(actions):
        pos = act[:3]
        rot = act[3:7]
        grip = "Open" if act[7] > 0.5 else "Closed"
        action_text.append(
            f"Action {i+1}:\n"
            f"Position: [{pos[0]:.2f}, {pos[1]:.2f}, {pos[2]:.2f}]\n"
            f"Rotation: [{rot[0]:.2f}, {rot[1]:.2f}, {rot[2]:.2f}, {rot[3]:.2f}]\n"
            f"Gripper: {grip}"
        )
    
    # Display action text
    ax2.text(0.05, 0.5, "\n\n".join(action_text), 
            va='center', ha='left', fontsize=8,
            bbox=dict(facecolor='white', alpha=0.8))
    ax2.axis('off')
    
    plt.tight_layout()
    plt.savefig(output_path, bbox_inches='tight', dpi=100)
    plt.close()

def visualize_training_progress(log_path, output_dir):
    """Generate training loss plot from logs"""
    # Simplified plotting without external dependencies
    losses = {'train': [], 'val': []}
    
    # Parse log file
    with open(log_path, 'r') as f:
        for line in f:
            if 'train/total_loss' in line:
                losses['train'].append(float(line.split()[-1]))
            elif 'eval/total_loss' in line:
                losses['val'].append(float(line.split()[-1]))
    
    # Create plot
    plt.figure(figsize=(8, 4))
    plt.plot(losses['train'], label='Training Loss')
    plt.plot(losses['val'], label='Validation Loss')
    plt.xlabel('Steps')
    plt.ylabel('Loss')
    plt.title('Training Progress')
    plt.legend()
    plt.grid(True)
    plt.savefig(os.path.join(output_dir, 'training_plot.png'), dpi=100)
    plt.close()

def save_sample_results(batch, output_dir, max_samples=3):
    """Save sample inputs/outputs for debugging"""
    os.makedirs(output_dir, exist_ok=True)
    
    for i in range(min(max_samples, len(batch['rgb']))):
        # Save RGB input
        rgb = batch['rgb'][i].cpu().permute(1,2,0).numpy()
        Image.fromarray((rgb*255).astype('uint8')).save(
            os.path.join(output_dir, f'sample{i}_input.png'))
        
        # Save action text
        with open(os.path.join(output_dir, f'sample{i}_actions.txt'), 'w') as f:
            f.write(f"Instruction: {batch['instruction'][i]}\n")
            f.write("Predicted Actions:\n")
            for j, act in enumerate(batch['action'][i]):
                f.write(f"Step {j}: {act.cpu().numpy().round(3)}\n")
