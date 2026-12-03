import json
from pathlib import Path
import CameraRayTracing as crt

import cv2
import numpy as np

# Load camera parameters from camera_config.json
CONFIG_PATH = Path(__file__).with_name("camera_config.json")
with CONFIG_PATH.open("r", encoding="utf-8") as f:
    camera_config = json.load(f)
    


def reverse_mapping(intersection_points, valid_mask, focal_point, Imager_Center, UL_vector, UB_vector):
    
    intrinsics = camera_config["intrinsics"]
    RCamera_IW = intrinsics["image_width"]
    RCamera_IH = intrinsics["image_height"]
    HW = intrinsics["sensor_half_width_m"]
    HH = intrinsics["sensor_half_height_m"]
    # Reverse mapping: ray directions from the front view focal point to each top-view ground point.
    source_ray_directions = intersection_points - focal_point

    # Sensor plane normal for the front view camera (points forward along optical axis)
    sensor_normal = np.cross(UL_vector, UB_vector)
    sensor_normal = sensor_normal / np.linalg.norm(sensor_normal)

    # Intersect reverse rays with the front view imager plane
    denominator = np.sum(source_ray_directions * sensor_normal, axis=2)
    s = np.sum((Imager_Center - focal_point) * sensor_normal) / (denominator + 1e-9)
    sensor_hit_points = focal_point + s[:, :, np.newaxis] * source_ray_directions

    # Convert 3D sensor hit points into normalized [-1, 1] and pixel coordinates
    offsets = sensor_hit_points - Imager_Center
    lambda_coords = np.sum(offsets * UL_vector, axis=2) / HW
    mu_coords = np.sum(offsets * UB_vector, axis=2) / HH

    map_x = ((lambda_coords + 1.0) * RCamera_IW - 1.0) / 2.0
    map_y = ((mu_coords + 1.0) * RCamera_IH - 1.0) / 2.0

    # Keep only points in front of the lens and inside the FV image bounds
    valid_mask &= (
        (s > 0.0)
        & (denominator > 0.0)
        & (map_x >= 0.0)
        & (map_x < RCamera_IW)
        & (map_y >= 0.0)
        & (map_y < RCamera_IH)
    )

    return map_x, map_y, valid_mask