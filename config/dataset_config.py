# config/dataset_config.py
import os
from dataclasses import dataclass
from typing import List

@dataclass
class DatasetConfig:
    """Configuration for CALVIN debug dataset processing."""
    dataset_name: str
    root_dir: str
    split: str = "train"
    use_depth: bool = False  # Disabled for debug dataset
    use_point_cloud: bool = False  # Disabled for faster processing
    use_action: bool = True  # Focus on action prediction
    image_size: int = 128  # Reduced from 256
    max_seq_length: int = 128  # Reduced from 512
    
    @property
    def dataset_path(self) -> str:
        return os.path.join(self.root_dir, self.dataset_name)

# Only CALVIN debug dataset
ROBOT_DATASETS = [
    DatasetConfig(
        dataset_name="calvin_debug",
        root_dir=r"C:\Users\arshd\OneDrive\Documents\3DVLA\3d-vla\data",
        image_size=128,
        max_seq_length=128,
        use_point_cloud=False
    )
]


# Disable HOI datasets for this implementation
# HOI_DATASETS = []

# Only use CALVIN dataset
ALL_DATASETS = ROBOT_DATASETS
