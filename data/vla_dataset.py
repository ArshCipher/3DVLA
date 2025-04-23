import os
import numpy as np
from torch.utils.data import Dataset
import torch
import glob

class VLADataset(Dataset):
    def __init__(self, data_root, task_types, split="train"):
        self.data_root = os.path.join(data_root, split)
        self.task_types = task_types

        if not os.path.exists(self.data_root):
            raise FileNotFoundError(f"Dataset path {self.data_root} does not exist!")

        # Find all .npz episode files
        self.episode_files = sorted(glob.glob(os.path.join(self.data_root, "*.npz")))
        if len(self.episode_files) == 0:
            raise ValueError(f"[ERROR] No .npz episode files found in: {self.data_root}")

        self.indices = []
        self.episode_index_map = []  # (episode_file_index, timestep)
        for i, ep in enumerate(self.episode_files):
            with np.load(ep) as data:
                num_timesteps = len(data["actions"])
                self.episode_index_map.extend([(i, t) for t in range(num_timesteps)])

    def __len__(self):
        return len(self.episode_index_map)

    def __getitem__(self, idx):
        episode_file_idx, timestep = self.episode_index_map[idx]
        episode_path = self.episode_files[episode_file_idx]

        with np.load(episode_path) as data:
            obs = torch.tensor(data["observations"][timestep], dtype=torch.float32)
            act = torch.tensor(data["actions"][timestep], dtype=torch.float32)
            sample = {"observations": obs, "actions": act}

            if "goals" in data:
                goal = torch.tensor(data["goals"][timestep], dtype=torch.float32)
                sample["goal"] = goal

        return sample
