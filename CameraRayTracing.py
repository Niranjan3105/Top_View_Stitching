import json
from pathlib import Path
import numpy as np

# Load camera parameters from camera_config.json
CONFIG_PATH = Path(__file__).with_name("camera_config.json")
with CONFIG_PATH.open("r", encoding="utf-8") as f:
    camera_config = json.load(f)

intrinsics = camera_config["intrinsics"]

# Real Camera parameters
RCamera_FL = intrinsics["focal_length_m"]
RCamera_HW = intrinsics["sensor_half_width_m"]
RCamera_HH = intrinsics["sensor_half_height_m"]
RCamera_IW = intrinsics["image_width"]
RCamera_IH = intrinsics["image_height"]





def cameraRayTracing(focal_point,UL_vector,UB_vector,Imager_Vector):
    #Calculating the center of the imager plane for the front view camera
    Imager_Center = focal_point + Imager_Vector * RCamera_FL

    #Normalizing the unit vectors to ensure they are of unit length mapping from -1 to 1 in the image plane.
    lambda_space = np.linspace(-1 + (1 / RCamera_IW), 1 - (1 / RCamera_IW), RCamera_IW)
    mu_space = np.linspace(-1 + (1 / RCamera_IH), 1 - (1 / RCamera_IH), RCamera_IH)
    lambda_grid, mu_grid = np.meshgrid(lambda_space, mu_space)

    #Converting every original image pixel into its 3D point on the original imager plane for the front view camera.
    pixel_positions_on_plane = (
        Imager_Center
        + (RCamera_HW * UL_vector) * lambda_grid[:, :, np.newaxis]
        + (RCamera_HH * UB_vector) * mu_grid[:, :, np.newaxis]
    )

    #Building rays from the original focal point through the original imager pixels for the front view camera into the calculated 3d world coordinates.
    ray_direction_vector = pixel_positions_on_plane - focal_point

    #Intersecting each ray with the ground plane z = 0 for the front view camera.
    Z_length = -focal_point[2] / (ray_direction_vector[:, :, 2] + 1e-9)

    #Calculating the intersection points of the rays with the ground plane for the front view camera.
    intersection_points = focal_point + ray_direction_vector * Z_length[:, :, np.newaxis]
    intersection_points = intersection_points[:, :, :2] # Extracting only the x and y coordinates of the intersection points for the front view camera.

    valid_mask = (Z_length > 0) & (Z_length < 5000) # Creating a mask to filter out invalid intersection points for the front view camera.
    
    
    return intersection_points, valid_mask, Imager_Center