# data/language_generator.py
import json
import random

class LanguageGenerator:
    def __init__(self, templates_path="calvin_templates.json"):
        """Simplified for CALVIN debug dataset"""
        with open(templates_path, 'r') as f:
            self.templates = json.load(f)
            
    def generate_instruction(self, task_type: str, metadata: dict) -> str:
        """Generate CALVIN-specific instructions"""
        # Use basic task types supported by debug dataset
        task_type = "action_prediction"  # Only core task
        template = random.choice(self.templates[task_type])
        
        # CALVIN debug uses simple position-based actions
        if "action" in metadata:
            action = metadata["action"]
            # Convert 7D action to simplified format [x,y,z,gripper]
            simplified_action = f"[{action[0]:.2f}, {action[1]:.2f}, {action[2]:.2f}, {int(action[6])}]"
            template = template.replace("ACTION", simplified_action)
        
        # Use frame-based description instead of object metadata
        if "frame_id" in metadata:
            template = template.replace("FRAME", f"Frame {metadata['frame_id']}")
            
        return template

    def generate_dataset(self, metadata_list: list) -> list:
        """Generate dataset for action prediction only"""
        return [{
            "id": meta["id"],
            "rgb_path": meta["rgb_path"],
            "instruction": self.generate_instruction("action_prediction", meta),
            "action": meta["action"]
        } for meta in metadata_list]
