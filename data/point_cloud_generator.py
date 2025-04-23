# data/point_cloud_generator.py
import numpy as np
import open3d as o3d
from PIL import Image

class PointCloudGenerator:
    def __init__(self, camera_intrinsic=None):
        """Optimized for CALVIN debug dataset (128x128 RGB-D)"""
        if camera_intrinsic is None:
            # CALVIN-compatible intrinsics for 128x128 images
            self.intrinsic = o3d.camera.PinholeCameraIntrinsic(
                width=128,
                height=128,
                fx=128.0,  # Focal length X
                fy=128.0,  # Focal length Y
                cx=64.0,   # Principal point X
                cy=64.0    # Principal point Y
            )
        else:
            self.intrinsic = camera_intrinsic

    def rgbd_to_point_cloud(self, color_image, depth_image, depth_scale=1.0):
        """Convert RGB-D to point cloud with CALVIN optimizations"""
        # Convert to numpy arrays if needed
        if isinstance(color_image, np.ndarray):
            color_image = Image.fromarray(color_image)
        if isinstance(depth_image, np.ndarray):
            depth_image = Image.fromarray(depth_image)

        # Create RGBD image with CALVIN-specific parameters
        rgbd = o3d.geometry.RGBDImage.create_from_color_and_depth(
            color=color_image,
            depth=depth_image,
            depth_scale=depth_scale,
            depth_trunc=2.0,  # Reduced from 3.0 for CALVIN scenes
            convert_rgb_to_intensity=False
        )

        # Generate point cloud
        pcd = o3d.geometry.PointCloud.create_from_rgbd_image(
            image=rgbd,
            intrinsic=self.intrinsic
        )

        # Post-processing for CALVIN dataset
        pcd = self._post_process_pcd(pcd)
        return pcd

    def _post_process_pcd(self, pcd):
        """Clean up point cloud for academic use cases"""
        # Remove statistical outliers
        pcd, _ = pcd.remove_statistical_outlier(nb_neighbors=20, std_ratio=2.0)
        
        # Voxel downsampling to reduce points
        pcd = pcd.voxel_down_sample(voxel_size=0.005)  # 5mm voxel size
        
        return pcd

    def save_point_cloud(self, pcd, filename):
        """Save with compression for academic projects"""
        o3d.io.write_point_cloud(
            filename, 
            pcd,
            write_ascii=True,  # Better for debugging
            compressed=True    # Save storage space
        )

    def load_point_cloud(self, filename):
        """Load point cloud with validation"""
        pcd = o3d.io.read_point_cloud(filename)
        if not pcd.has_points():
            raise ValueError(f"Invalid point cloud file: {filename}")
        return pcd

    @staticmethod
    def visualize_pcd(pcd):
        """Quick visualization for academic debugging"""
        o3d.visualization.draw_geometries([pcd])
