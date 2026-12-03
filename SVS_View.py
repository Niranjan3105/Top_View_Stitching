import json
from pathlib import Path
import CameraRayTracing as crt
import ReverseMapping as rm

import cv2
import numpy as np

# Load camera parameters from camera_config.json
CONFIG_PATH = Path(__file__).with_name("camera_config.json")
with CONFIG_PATH.open("r", encoding="utf-8") as f:
    camera_config = json.load(f)

intrinsics = camera_config["intrinsics"]
cameras = camera_config["cameras"]

# Importing the 4 SVS camera images and converting them to RGB format for processing.
FV = cv2.cvtColor(cv2.imread(cameras["FV"]["image_path"]), cv2.COLOR_BGR2RGB)
ML = cv2.cvtColor(cv2.imread(cameras["ML"]["image_path"]), cv2.COLOR_BGR2RGB)
MR = cv2.cvtColor(cv2.imread(cameras["MR"]["image_path"]), cv2.COLOR_BGR2RGB)
RV = cv2.cvtColor(cv2.imread(cameras["RV"]["image_path"]), cv2.COLOR_BGR2RGB)

# Real Camera parameters
RCamera_FL = intrinsics["focal_length_m"]
RCamera_HW = intrinsics["sensor_half_width_m"]
RCamera_HH = intrinsics["sensor_half_height_m"]
RCamera_IW = intrinsics["image_width"]
RCamera_IH = intrinsics["image_height"]

# FV camera parameters
fv_cfg = cameras["FV"]
FV_focal_point = np.array(fv_cfg["position"], dtype=float)
FV_UL_vector = np.array(fv_cfg["u_length"], dtype=float)
FV_UB_vector = np.array(fv_cfg["u_breadth"], dtype=float)
FV_Imager_Vector = np.array(fv_cfg["Image_vector"], dtype=float)
FV_intersection_points, FV_valid_mask, FV_Imager_Center = crt.cameraRayTracing(FV_focal_point, FV_UL_vector, FV_UB_vector, FV_Imager_Vector)
FV_valid_pixels = FV[FV_valid_mask] # Keep original 2D FV intact for cv2.remap
FV_intersection_points = FV_intersection_points[FV_valid_mask]

# RV camera parameters
rv_cfg = cameras["RV"]
RV_focal_point = np.array(rv_cfg["position"], dtype=float)
RV_UL_vector = np.array(rv_cfg["u_length"], dtype=float)
RV_UB_vector = np.array(rv_cfg["u_breadth"], dtype=float)
RV_Imager_Vector = np.array(rv_cfg["Image_vector"], dtype=float)
RV_intersection_points, RV_valid_mask, RV_Imager_Center = crt.cameraRayTracing(RV_focal_point, RV_UL_vector, RV_UB_vector, RV_Imager_Vector)
RV_valid_pixels = RV[RV_valid_mask] # Keep original 2D RV intact for cv2.remap
RV_intersection_points = RV_intersection_points[RV_valid_mask]

# ML camera parameters
ml_cfg = cameras["ML"]
ML_focal_point = np.array(ml_cfg["position"], dtype=float)
ML_UL_vector = np.array(ml_cfg["u_length"], dtype=float)
ML_UB_vector = np.array(ml_cfg["u_breadth"], dtype=float)
ML_Imager_Vector = np.array(ml_cfg["Image_vector"], dtype=float)
ML_intersection_points, ML_valid_mask, ML_Imager_Center = crt.cameraRayTracing(ML_focal_point, ML_UL_vector, ML_UB_vector, ML_Imager_Vector)
ML_valid_pixels = ML[ML_valid_mask] # Keep original 2D ML intact for cv2.remap
ML_intersection_points = ML_intersection_points[ML_valid_mask]

#MR camera parameters
mr_cfg = cameras["MR"]
MR_focal_point = np.array(mr_cfg["position"], dtype=float)
MR_UL_vector = np.array(mr_cfg["u_length"], dtype=float)
MR_UB_vector = np.array(mr_cfg["u_breadth"], dtype=float)
MR_Imager_Vector = np.array(mr_cfg["Image_vector"], dtype=float)
MR_intersection_points, MR_valid_mask, MR_Imager_Center = crt.cameraRayTracing(MR_focal_point, MR_UL_vector, MR_UB_vector, MR_Imager_Vector)
MR_valid_pixels = MR[MR_valid_mask] # Keep original 2D MR intact for cv2.remap
MR_intersection_points = MR_intersection_points[MR_valid_mask]

#synthetic top-view image parameters (25m x 25m ground coverage)
TV_IW = 1920 # Top-view image width in pixels
TV_IH = 1920 # Top-view image height in pixels

TV_focal_point = np.array([0.0, 0.0, 25.0]) # Focal point of the synthetic top-view camera
TV_FL = 0.05 # Focal length of the synthetic top-view camera
TV_HW = 0.025 # Sensor half-width of the synthetic top-view camera
TV_HH = 0.025 # Sensor half-height of the synthetic top-view camera
TV_Imager_Vector = np.array([0.0, 0.0, -1.0]) # Unit vector pointing to the center of the synthetic top-view imager
TV_Imager_Center = TV_focal_point + TV_Imager_Vector * TV_FL #calculating the center of the imager plane for the synthetic top-view camera
TV_UL_vector = np.array([-1.0, 0.0, 0.0]) # Unit vector pointing to the upper-left corner of the synthetic top-view image
TV_UB_vector = np.array([0.0, 1.0, 0.0]) # Unit vector pointing to the upper boundary of the synthetic top-view image

#converting every original image pixel into its 3D point on the original imager plane for the synthetic top-view camera.
TV_lambda_space = np.linspace(-1 + (1 / TV_IW), 1 - (1 / TV_IW), TV_IW)
TV_mu_space = np.linspace(-1 + (1 / TV_IH), 1 - (1 / TV_IH), TV_IH)
TV_lambda_grid, TV_mu_grid = np.meshgrid(TV_lambda_space, TV_mu_space)

#converting every original image pixel into its 3D point on the original imager plane for the synthetic top-view camera.
TV_pixel_positions_on_plane = (
    TV_Imager_Center
    + (TV_HW * TV_UL_vector) * TV_lambda_grid[:, :, np.newaxis]
    + (TV_HH * TV_UB_vector) * TV_mu_grid[:, :, np.newaxis]
)

# Projecting the synthetic top-view imager pixels onto the ground plane (Z = 0).
TV_ray_direction_vector = TV_pixel_positions_on_plane - TV_focal_point
TV_Z_length = -TV_focal_point[2] / (TV_ray_direction_vector[:, :, 2] + 1e-9)
TV_intersection_points = TV_focal_point + TV_ray_direction_vector * TV_Z_length[:, :, np.newaxis]
TV_intersection_points[:, :, 2] = 0.0

F_map_x, F_map_y, TV_FV_valid_mask = rm.reverse_mapping(
    TV_intersection_points,
    np.ones((TV_IH, TV_IW), dtype=bool),
    FV_focal_point,
    FV_Imager_Center,
    FV_UL_vector,
    FV_UB_vector,
)

R_map_x, R_map_y, TV_RV_valid_mask = rm.reverse_mapping(
    TV_intersection_points, 
    np.ones((TV_IH, TV_IW), dtype=bool),
    RV_focal_point,
    RV_Imager_Center,
    RV_UL_vector,
    RV_UB_vector,
)

ML_map_x, ML_map_y, TV_ML_valid_mask = rm.reverse_mapping(
    TV_intersection_points,
    np.ones((TV_IH, TV_IW), dtype=bool),
    ML_focal_point,
    ML_Imager_Center,
    ML_UL_vector,   
    ML_UB_vector,
)

MR_map_x, MR_map_y, TV_MR_valid_mask = rm.reverse_mapping(
    TV_intersection_points,
    np.ones((TV_IH, TV_IW), dtype=bool),
    MR_focal_point,
    MR_Imager_Center,
    MR_UL_vector,
    MR_UB_vector,
)




# Remap the Front View image onto the Top View grid
top_view_FV = cv2.remap(
    FV,
    F_map_x.astype(np.float32),
    F_map_y.astype(np.float32),
    interpolation=cv2.INTER_LINEAR,
    borderMode=cv2.BORDER_CONSTANT,
    borderValue=(0, 0, 0),
)
top_view_FV[~TV_FV_valid_mask] = 0

top_view_RV = cv2.remap(
    RV,
    R_map_x.astype(np.float32),
    R_map_y.astype(np.float32),
    interpolation=cv2.INTER_LINEAR,
    borderMode=cv2.BORDER_CONSTANT,
    borderValue=(0, 0, 0),
)
top_view_RV[~TV_RV_valid_mask] = 0

top_view_ML = cv2.remap(
    ML,
    ML_map_x.astype(np.float32),
    ML_map_y.astype(np.float32),
    interpolation=cv2.INTER_LINEAR,
    borderMode=cv2.BORDER_CONSTANT,
    borderValue=(0, 0, 0),
)
top_view_ML[~TV_ML_valid_mask] = 0

top_view_MR = cv2.remap(
    MR,
    MR_map_x.astype(np.float32),
    MR_map_y.astype(np.float32),
    interpolation=cv2.INTER_LINEAR,
    borderMode=cv2.BORDER_CONSTANT,
    borderValue=(0, 0, 0),
)
top_view_MR[~TV_MR_valid_mask] = 0

# Overlay all 4 transformed views onto a single top-view image (averaging overlapping valid pixels)
views_and_masks = [
    (top_view_FV, TV_FV_valid_mask),
    (top_view_RV, TV_RV_valid_mask),
    (top_view_ML, TV_ML_valid_mask),
    (top_view_MR, TV_MR_valid_mask),
]

accum = np.zeros((TV_IH, TV_IW, 3), dtype=np.float32)
weight_sum = np.zeros((TV_IH, TV_IW), dtype=np.float32)

for view, mask in views_and_masks:
    accum[mask] += view[mask]
    weight_sum[mask] += 1.0

combined_mask = weight_sum > 0
top_view_combined = np.zeros((TV_IH, TV_IW, 3), dtype=np.uint8)
top_view_combined[combined_mask] = np.clip(
    accum[combined_mask] / weight_sum[combined_mask, np.newaxis],
    0,
    255,
).astype(np.uint8)

cv2.imwrite("SVS_Top_View_Combined.png", cv2.cvtColor(top_view_combined, cv2.COLOR_RGB2BGR))
print(f"Saved SVS_Top_View_Combined.png ({np.count_nonzero(combined_mask):,} valid pixels)")
