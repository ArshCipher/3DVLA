# models/vla_model.py
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict

from models.backbone.vla_backbone import VLABackbone

class VLAModel(nn.Module):
    def __init__(self, config):
        super(VLAModel, self).__init__()
        self.config = config
        self.backbone = VLABackbone(config)
        # No diffusion, no projector, no point cloud

    def preprocess_inputs(self, inputs):
        """Preprocess inputs for backbone."""
        rgb = inputs.get("rgb")
        instruction = inputs.get("instruction")
        processor_inputs = self.backbone.processor(
            images=rgb,
            text=instruction,
            padding="max_length",
            max_length=self.config.max_seq_length,
            truncation=True,
            return_tensors="pt"
        )
        # Move to correct device
        for k, v in processor_inputs.items():
            if isinstance(v, torch.Tensor):
                processor_inputs[k] = v.to(rgb.device)
        return processor_inputs

    def encode_action_tokens(self, outputs, inputs):
        """Encode action tokens from language model outputs."""
        # This is a placeholder for your actual action decoding logic.
        # For CALVIN, you may simply use the model's logits as action predictions.
        # Here, we assume the last hidden state is used for regression.
        # You may need to adapt this depending on your backbone's output.
        # For demonstration, let's just take the mean-pooled last hidden state and map to 7D.
        hidden = outputs.encoder_last_hidden_state  # [B, L, D]
        pooled = hidden.mean(dim=1)  # [B, D]
        action_pred = nn.Linear(pooled.size(-1), 7).to(pooled.device)(pooled)  # [B, 7]
        return action_pred

    def compute_action_loss(self, predicted_actions, target_actions):
        """Compute loss for action prediction."""
        if predicted_actions is None or target_actions is None:
            return torch.tensor(0.0, device=predicted_actions.device if predicted_actions is not None else "cpu")
        return F.mse_loss(predicted_actions, target_actions)

    def forward(self, inputs):
        # Preprocess inputs
        processor_inputs = self.preprocess_inputs(inputs)
        # Forward through backbone
        backbone_outputs = self.backbone(processor_inputs)
        # Predict actions (regression)
        predicted_actions = self.encode_action_tokens(backbone_outputs, processor_inputs)
        # Compute loss if target actions are provided
        losses = {}
        if "action" in inputs and inputs["action"] is not None:
            action_loss = self.compute_action_loss(predicted_actions, inputs["action"])
            losses["action_loss"] = action_loss
            losses["total_loss"] = action_loss
        return {
            "losses": losses,
            "predicted_actions": predicted_actions
        }
