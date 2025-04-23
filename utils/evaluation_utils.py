# utils/evaluation_utils.py
import torch
import torch.nn.functional as F

def compute_metrics(predictions, targets):
    """Compute action prediction metrics for CALVIN 7D actions"""
    # Calculate L2 position error (first 3 dimensions)
    pos_error = F.mse_loss(predictions[:, :3], targets[:, :3]).item()
    
    # Calculate quaternion angular error (next 4 dimensions)
    quat_pred = predictions[:, 3:7]
    quat_target = targets[:, 3:7]
    dot_product = torch.sum(quat_pred * quat_target, dim=1)
    angular_error = torch.mean(2 * torch.acos(torch.abs(dot_product))).item()
    
    # Calculate gripper accuracy (last dimension)
    gripper_acc = ((predictions[:, 7] > 0.5) == (targets[:, 7] > 0.5)).float().mean().item()
    
    # Composite success rate (position < 5cm, rotation < 15°, gripper correct)
    success_mask = (
        (torch.norm(predictions[:, :3] - targets[:, :3], dim=1) < 0.05) &
        (2 * torch.acos(torch.abs(dot_product)) < torch.deg2rad(torch.tensor(15.0))) &
        ((predictions[:, 7] > 0.5) == (targets[:, 7] > 0.5))
    )
    success_rate = success_mask.float().mean().item()

    return {
        "position_l2": pos_error,
        "rotation_angular": angular_error,
        "gripper_acc": gripper_acc,
        "success_rate": success_rate
    }
