
# ================================================================
# ROMA MULTIPLE-FRAME SATELLITE MAP MATCHING
#
# Features:
# 1. RoMa matching
# 2. RANSAC homography
# 3. Inlier and outlier calculation
# 4. Drone position estimation
# 5. GPS localization error
# 6. Processing time measurement
# 7. Drone and satellite ROI visualization
# 8. Total matches visualization
# 9. Inlier matches visualization
# 10. Outlier matches visualization
# 11. GPS vs estimated position visualization
# 12. Combined visualization dashboard
# 13. CSV result and performance reports
# ================================================================


# ================================================================
# 1. IMPORT LIBRARIES
# ================================================================

import os
import time
import cv2
import torch
import numpy as np
import pandas as pd
import rasterio
import matplotlib.pyplot as plt

from pathlib import Path
from datetime import datetime
from romatch import roma_outdoor


# ================================================================
# 2. CONFIGURATION
# ================================================================

BASE_DIR = Path(
    "/home/sandiya/raw_data/extracted_20261105"
)

FRAME_DIR = BASE_DIR / "selected_frames_data"

ROI_DIR = BASE_DIR / "satellite_rois"

MAP_PATH = (
    BASE_DIR / "19gb_map" / "r2_map_tiff.tif"
)

ROI_SUMMARY_PATH = (
    BASE_DIR / "roi_extraction_summary.csv"
)

FRAME_TIMESTAMP_PATH = (
    BASE_DIR / "frame_timestamps.csv"
)

GPS_PATH = (
    BASE_DIR / "gps.csv"
)

ALTITUDE_PATH = (
    BASE_DIR / "relative_altitude.csv"
)

# IMU orientation extracted from the same ROS bag.
IMU_ORIENTATION_PATH = (
    BASE_DIR / "imu_orientation.csv"
)


# ================================================================
# 3. OUTPUT DIRECTORIES
# ================================================================

OUTPUT_DIR = BASE_DIR / "roma_batch_results"

RESULT_DIR = OUTPUT_DIR / "results"

PERFORMANCE_DIR = OUTPUT_DIR / "performance"

MATCHING_DIR = OUTPUT_DIR / "matching_images"

VISUALIZATION_DIR = OUTPUT_DIR / "visualizations"


for folder in [
    OUTPUT_DIR,
    RESULT_DIR,
    PERFORMANCE_DIR,
    MATCHING_DIR,
    VISUALIZATION_DIR
]:
    folder.mkdir(parents=True, exist_ok=True)


RESULT_CSV = (
    RESULT_DIR / "roma_localization_results.csv"
)

TIMING_CSV = (
    RESULT_DIR / "roma_processing_times.csv"
)

SUMMARY_CSV = (
    RESULT_DIR / "roma_overall_summary.csv"
)


# ================================================================
# 4. ROMA PARAMETERS
# ================================================================

NUM_MATCHES = 5000

RANSAC_THRESHOLD = 8.0

RANSAC_ITERATIONS = 10000

RANSAC_CONFIDENCE = 0.999

GPS_SYNC_TOLERANCE = 0.5

# Maximum allowed difference between a camera frame and its nearest IMU sample.
IMU_SYNC_TOLERANCE = 0.5

# Assumptions for the tilt correction:
# - roll_deg, pitch_deg, yaw_deg use standard ROS ENU/FLU Euler convention.
# - camera optical axis is aligned with the vehicle's body-down axis.
# - relative_altitude_m is used as an approximation of height above ground.
# Verify these conventions against the code that created imu_orientation.csv.
MAX_TILT_FROM_VERTICAL_DEG = 80.0

USE_CUSTOM_CORR = False

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


# None = process all frames.
# For initial testing, use 5.

MAX_FRAMES = 300

CHECKPOINT_EVERY = 10


# ================================================================
# 5. VISUALIZATION SETTINGS
# ================================================================

# Display combined visualization in Jupyter.
DISPLAY_VISUALIZATIONS = True

# Maximum display dimensions for matching images.
VISUALIZATION_MAX_WIDTH = 1200

VISUALIZATION_MAX_HEIGHT = 700

# None means draw all available matches.
VISUALIZATION_MAX_MATCHES = None


print("=" * 65)
print("ROMA MULTIPLE-FRAME SMM")
print("=" * 65)

print("Device:", DEVICE)

if DEVICE == "cuda":
    print("GPU:", torch.cuda.get_device_name(0))

print("Frames directory:", FRAME_DIR)
print("ROI directory:", ROI_DIR)
print("Satellite map:", MAP_PATH)

print("Requested matches:", NUM_MATCHES)

print("Visualization directory:", VISUALIZATION_DIR)
print("IMU orientation CSV:", IMU_ORIENTATION_PATH)
print("IMU sync tolerance:", IMU_SYNC_TOLERANCE, "seconds")
print("Tilt correction assumes standard ROS ENU/FLU Euler angles.")
print("=" * 65)


# ================================================================
# 6. VERIFY INPUT FILES
# ================================================================

required_files = [
    FRAME_DIR,
    ROI_DIR,
    MAP_PATH,
    ROI_SUMMARY_PATH,
    FRAME_TIMESTAMP_PATH,
    GPS_PATH,
    ALTITUDE_PATH,
    IMU_ORIENTATION_PATH
]

for path in required_files:

    if not path.exists():

        raise FileNotFoundError(
            f"Required input not found: {path}"
        )

print("\nAll input paths verified!")


# ================================================================
# 7. READ CSV FILES
# ================================================================

print("\nReading CSV files...")

roi_df = pd.read_csv(ROI_SUMMARY_PATH)

frame_timestamp_df = pd.read_csv(
    FRAME_TIMESTAMP_PATH
)

gps_df = pd.read_csv(GPS_PATH)

altitude_df = pd.read_csv(ALTITUDE_PATH)

imu_df = pd.read_csv(IMU_ORIENTATION_PATH)


print("ROI summary rows:", len(roi_df))

print("Frame timestamp rows:", len(frame_timestamp_df))

print("GPS rows:", len(gps_df))

print("Relative altitude rows:", len(altitude_df))
print("IMU orientation rows:", len(imu_df))


# ================================================================
# 8. PREPARE FRAME TIMESTAMP LOOKUP
# ================================================================

frame_timestamp_df["frame_timestamp_ns"] = (

    pd.to_numeric(
        frame_timestamp_df["frame_timestamp_sec"]
    ) * 1_000_000_000

    +

    pd.to_numeric(
        frame_timestamp_df["header_timestamp_nanosec"]
    )
)

timestamp_lookup = {

    str(row["frame_filename"]): int(
        row["frame_timestamp_ns"]
    )

    for _, row in frame_timestamp_df.iterrows()

}

# Use seconds for nearest-sample matching. This avoids converting large
# epoch nanosecond values stored as float64 and is more than adequate for
# the 0.5-second synchronization tolerance.
frame_timestamp_df["frame_time_sec"] = (
    pd.to_numeric(frame_timestamp_df["frame_timestamp_sec"], errors="coerce")
    + pd.to_numeric(
        frame_timestamp_df["header_timestamp_nanosec"], errors="coerce"
    ) / 1e9
)

frame_time_lookup = {
    str(row["frame_filename"]): float(row["frame_time_sec"])
    for _, row in frame_timestamp_df.iterrows()
    if pd.notna(row["frame_time_sec"])
}

required_imu_columns = [
    "header_timestamp_sec", "roll_deg", "pitch_deg", "yaw_deg"
]
missing_imu_columns = [
    column for column in required_imu_columns
    if column not in imu_df.columns
]
if missing_imu_columns:
    raise ValueError(
        f"Missing required IMU columns: {missing_imu_columns}"
    )

for column in required_imu_columns:
    imu_df[column] = pd.to_numeric(imu_df[column], errors="coerce")

imu_df = imu_df.dropna(subset=required_imu_columns).copy()
imu_df = imu_df.sort_values("header_timestamp_sec").reset_index(drop=True)

if imu_df.empty:
    raise ValueError("No valid timestamp/roll/pitch/yaw rows in IMU CSV.")

imu_times = imu_df["header_timestamp_sec"].to_numpy(dtype=np.float64)

print(
    "IMU timestamp coverage:",
    f"{imu_times[0]:.6f} to {imu_times[-1]:.6f}"
)


# ================================================================
# 9. PREPARE ROI LOOKUP
# ================================================================

roi_df["filename"] = (
    roi_df["filename"].fillna("").astype(str)
)

roi_lookup = {

    row["filename"]: row

    for _, row in roi_df.iterrows()

    if row["filename"] != ""

}


# ================================================================
# 10. GET FRAME LIST
# ================================================================

frame_files = sorted(

    list(FRAME_DIR.glob("*.jpg"))

    +

    list(FRAME_DIR.glob("*.jpeg"))

    +

    list(FRAME_DIR.glob("*.png"))

)

if MAX_FRAMES is not None:

    frame_files = frame_files[:MAX_FRAMES]


TOTAL_FRAMES = len(frame_files)

print("\nTotal frames selected:", TOTAL_FRAMES)

if TOTAL_FRAMES == 0:

    raise RuntimeError("No drone frames found!")


# ================================================================
# 11. LOAD ROMA MODEL ONLY ONCE
# ================================================================

print("\nLoading RoMa Outdoor model...")

if DEVICE == "cuda":

    torch.cuda.synchronize()

model_load_start = time.perf_counter()


roma_model = roma_outdoor(

    device=DEVICE,

    use_custom_corr=USE_CUSTOM_CORR

)


if DEVICE == "cuda":

    torch.cuda.synchronize()


MODEL_INITIALIZATION_TIME = (
    time.perf_counter() - model_load_start
)


print("\nRoMa model loaded successfully!")

print(
    "Model initialization time:",
    round(MODEL_INITIALIZATION_TIME, 4),
    "seconds"
)


# ================================================================
# 12. HELPER FUNCTIONS
# ================================================================

def synchronize_device():

    if DEVICE == "cuda":

        torch.cuda.synchronize()


def to_numpy(data):

    if torch.is_tensor(data):

        data = data.detach().cpu().numpy()

    return np.asarray(data)


def calculate_localization_error(
    gps_lat,
    gps_lon,
    estimated_lat,
    estimated_lon
):

    """
    Calculate east, north and horizontal localization error.

    Positive east = estimated position east of GPS.
    Positive north = estimated position north of GPS.
    """

    mean_lat = np.radians(
        (gps_lat + estimated_lat) / 2.0
    )

    east_error = (

        (estimated_lon - gps_lon)

        * 111320.0

        * np.cos(mean_lat)

    )

    north_error = (

        (estimated_lat - gps_lat)

        * 110574.0

    )

    horizontal_error = np.sqrt(

        east_error ** 2

        +

        north_error ** 2

    )

    return (
        east_error,
        north_error,
        horizontal_error
    )


def get_nearest_imu_orientation(frame_time_sec):
    """
    Return nearest IMU roll/pitch/yaw sample for a frame timestamp.
    No extrapolation is performed outside the IMU time range.
    """
    if not np.isfinite(frame_time_sec):
        raise ValueError("Frame timestamp is not finite.")

    insert_pos = int(np.searchsorted(imu_times, frame_time_sec))

    candidates = []
    if insert_pos < len(imu_times):
        candidates.append(insert_pos)
    if insert_pos > 0:
        candidates.append(insert_pos - 1)

    if not candidates:
        raise ValueError("No IMU samples are available.")

    best_idx = min(
        candidates,
        key=lambda idx: abs(imu_times[idx] - frame_time_sec)
    )

    difference = float(imu_times[best_idx] - frame_time_sec)

    if abs(difference) > IMU_SYNC_TOLERANCE:
        raise ValueError(
            f"Nearest IMU sample is outside tolerance: "
            f"{difference:.6f} seconds"
        )

    sample = imu_df.iloc[best_idx]

    return {
        "roll_deg": float(sample["roll_deg"]),
        "pitch_deg": float(sample["pitch_deg"]),
        "yaw_deg": float(sample["yaw_deg"]),
        "imu_timestamp_sec": float(sample["header_timestamp_sec"]),
        "imu_sync_difference_sec": difference
    }


def calculate_tilt_displacement_enu(
    altitude_m, roll_deg, pitch_deg, yaw_deg
):
    """
    Calculate horizontal displacement from the drone's vertical nadir
    point to the ground intersection of the camera centre ray.

    Assumptions:
      * Euler angles describe body orientation in standard ROS ENU/FLU.
      * The camera points along the body-down axis (0, 0, -1) in FLU.
      * The ground is locally horizontal.
      * altitude_m is height above that ground plane.

    Returns (east_m, north_m). These are the displacement of the tilted
    camera ray from the vertical nadir point. To estimate the nadir
    position from RoMa's camera-centre ground point, SUBTRACT them.
    """
    values = np.asarray(
        [altitude_m, roll_deg, pitch_deg, yaw_deg], dtype=np.float64
    )
    if not np.isfinite(values).all():
        raise ValueError("Non-finite altitude or IMU orientation.")
    if altitude_m <= 0:
        raise ValueError(
            "Relative altitude must be positive for tilt correction."
        )

    roll = np.radians(roll_deg)
    pitch = np.radians(pitch_deg)
    yaw = np.radians(yaw_deg)

    # Body-down camera ray [0, 0, -1] rotated into ENU by Rz(yaw)Ry(pitch)Rx(roll).
    ray_east = (
        -np.cos(yaw) * np.sin(pitch)
        - np.sin(yaw) * np.sin(roll) * np.cos(pitch)
    )
    ray_north = (
        -np.sin(yaw) * np.sin(pitch)
        + np.cos(yaw) * np.sin(roll) * np.cos(pitch)
    )
    ray_up = -np.cos(roll) * np.cos(pitch)

    if ray_up >= 0:
        raise ValueError(
            "Camera centre ray does not point toward the ground."
        )

    tilt_from_vertical = np.degrees(
        np.arccos(np.clip(-ray_up, -1.0, 1.0))
    )
    if tilt_from_vertical > MAX_TILT_FROM_VERTICAL_DEG:
        raise ValueError(
            f"Tilt {tilt_from_vertical:.2f} degrees exceeds configured "
            f"limit {MAX_TILT_FROM_VERTICAL_DEG:.2f} degrees."
        )

    # Intersect the ray from camera height altitude_m with local z=0 plane.
    ray_parameter = altitude_m / (-ray_up)
    east_displacement = ray_parameter * ray_east
    north_displacement = ray_parameter * ray_north

    return float(east_displacement), float(north_displacement)


def offset_latlon_by_enu(latitude, longitude, east_m, north_m):
    """Apply a small local ENU offset to WGS84 latitude/longitude."""
    latitude_rad = np.radians(latitude)
    cos_lat = np.cos(latitude_rad)
    if abs(cos_lat) < 1e-8:
        raise ValueError("Longitude correction is unstable near the poles.")

    corrected_latitude = latitude + north_m / 110574.0
    corrected_longitude = longitude + east_m / (
        111320.0 * cos_lat
    )
    return float(corrected_latitude), float(corrected_longitude)


# ================================================================
# 13. MATCH VISUALIZATION FUNCTION
# ================================================================

def create_match_visualization(
    drone_image,
    satellite_image,
    drone_points,
    satellite_points,
    selected_mask,
    output_path,
    title,
    match_color=(0, 255, 0),
    max_matches=None
):

    """
    Draw RoMa correspondences between drone image and satellite ROI.

    selected_mask:
        None  = all matches
        True  = RANSAC inliers
        False = RANSAC outliers
    """

    drone_height, drone_width = drone_image.shape[:2]

    roi_height, roi_width = satellite_image.shape[:2]


    # ------------------------------------------------------------
    # SELECT MATCHES
    # ------------------------------------------------------------

    if selected_mask is None:

        selected_mask = np.ones(
            len(drone_points),
            dtype=bool
        )

    selected_mask = np.asarray(
        selected_mask
    ).reshape(-1).astype(bool)


    selected_drone = drone_points[selected_mask]

    selected_satellite = satellite_points[selected_mask]


    # ------------------------------------------------------------
    # LIMIT MATCHES IF REQUESTED
    # ------------------------------------------------------------

    if (
        max_matches is not None
        and len(selected_drone) > max_matches
    ):

        indices = np.linspace(
            0,
            len(selected_drone) - 1,
            max_matches,
            dtype=int
        )

        selected_drone = selected_drone[indices]

        selected_satellite = selected_satellite[indices]


    # ------------------------------------------------------------
    # RESIZE IMAGES FOR VISUALIZATION
    # ------------------------------------------------------------

    drone_scale = min(

        VISUALIZATION_MAX_WIDTH / drone_width,

        VISUALIZATION_MAX_HEIGHT / drone_height,

        1.0

    )

    roi_scale = min(

        VISUALIZATION_MAX_WIDTH / roi_width,

        VISUALIZATION_MAX_HEIGHT / roi_height,

        1.0

    )


    drone_display = cv2.resize(

        drone_image,

        None,

        fx=drone_scale,

        fy=drone_scale,

        interpolation=cv2.INTER_AREA

    )


    satellite_display = cv2.resize(

        satellite_image,

        None,

        fx=roi_scale,

        fy=roi_scale,

        interpolation=cv2.INTER_AREA

    )


    # ------------------------------------------------------------
    # CREATE KEYPOINTS
    # ------------------------------------------------------------

    drone_keypoints = [

        cv2.KeyPoint(

            float(point[0] * drone_scale),

            float(point[1] * drone_scale),

            4

        )

        for point in selected_drone

    ]


    satellite_keypoints = [

        cv2.KeyPoint(

            float(point[0] * roi_scale),

            float(point[1] * roi_scale),

            4

        )

        for point in selected_satellite

    ]


    # ------------------------------------------------------------
    # CREATE MATCH OBJECTS
    # ------------------------------------------------------------

    match_objects = [

        cv2.DMatch(i, i, 0)

        for i in range(len(drone_keypoints))

    ]


    # ------------------------------------------------------------
    # DRAW MATCHES
    # ------------------------------------------------------------

    match_image = cv2.drawMatches(

        drone_display,

        drone_keypoints,

        satellite_display,

        satellite_keypoints,

        match_objects,

        None,

        matchColor=match_color,

        singlePointColor=(255, 0, 0),

        flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS

    )


    # Add title.
    cv2.putText(

        match_image,

        title,

        (20, 40),

        cv2.FONT_HERSHEY_SIMPLEX,

        1.0,

        (255, 255, 255),

        2,

        cv2.LINE_AA

    )


    cv2.imwrite(
        str(output_path),
        match_image
    )

    return match_image


# ================================================================
# 14. POSITION VISUALIZATION FUNCTION
# ================================================================

def create_position_visualization(

    satellite_image,

    estimated_roi_x,

    estimated_roi_y,

    gps_latitude,

    gps_longitude,

    estimated_latitude,

    estimated_longitude,

    localization_error,

    output_path,

    corrected_roi_x=None,

    corrected_roi_y=None,

    corrected_error=None

):

    """
    Display GPS, original RoMa estimate, and tilt-corrected position on satellite ROI.

    GPS marker:
        Green cross

    Estimated position:
        Red cross
    """

    display = satellite_image.copy()

    roi_height, roi_width = display.shape[:2]


    # GPS position is the ROI center under the existing
    # centered-ROI coordinate calculation.

    gps_x = int(round((roi_width - 1) / 2.0))

    gps_y = int(round((roi_height - 1) / 2.0))


    estimated_x = int(round(estimated_roi_x))

    estimated_y = int(round(estimated_roi_y))


    # ------------------------------------------------------------
    # GPS POSITION
    # ------------------------------------------------------------

    cv2.drawMarker(

        display,

        (gps_x, gps_y),

        (0, 255, 0),

        markerType=cv2.MARKER_CROSS,

        markerSize=100,

        thickness=12

    )


    # ------------------------------------------------------------
    # ESTIMATED POSITION
    # ------------------------------------------------------------

    cv2.drawMarker(

        display,

        (estimated_x, estimated_y),

        (0, 0, 255),

        markerType=cv2.MARKER_TILTED_CROSS,

        markerSize=100,

        thickness=12

    )


    # ------------------------------------------------------------
    # TILT-CORRECTED POSITION
    # ------------------------------------------------------------

    corrected_point_valid = (
        corrected_roi_x is not None
        and corrected_roi_y is not None
        and np.isfinite(corrected_roi_x)
        and np.isfinite(corrected_roi_y)
        and 0 <= corrected_roi_x < roi_width
        and 0 <= corrected_roi_y < roi_height
    )

    if corrected_point_valid:
        corrected_x = int(round(corrected_roi_x))
        corrected_y = int(round(corrected_roi_y))

        cv2.drawMarker(
            display,
            (corrected_x, corrected_y),
            (0, 165, 255),
            markerType=cv2.MARKER_DIAMOND,
            markerSize=100,
            thickness=12
        )

        cv2.line(
            display,
            (estimated_x, estimated_y),
            (corrected_x, corrected_y),
            (0, 165, 255),
            6
        )

    # Legend.
    cv2.putText(
        display, "GPS", (30, 55),
        cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 255, 0), 3
    )
    cv2.putText(
        display, "RoMa", (30, 105),
        cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 0, 255), 3
    )
    if corrected_point_valid:
        cv2.putText(
            display, "Tilt corrected", (30, 155),
            cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 165, 255), 3
        )

    # ------------------------------------------------------------
    # CONNECT GPS AND ESTIMATED POSITION
    # ------------------------------------------------------------

    cv2.line(

        display,

        (gps_x, gps_y),

        (estimated_x, estimated_y),

        (255, 255, 0),

        8

    )


    # ------------------------------------------------------------
    # RESIZE FOR DISPLAY
    # ------------------------------------------------------------

    scale = min(

        VISUALIZATION_MAX_WIDTH / roi_width,

        VISUALIZATION_MAX_HEIGHT / roi_height,

        1.0

    )


    display = cv2.resize(

        display,

        None,

        fx=scale,

        fy=scale,

        interpolation=cv2.INTER_AREA

    )


    cv2.imwrite(

        str(output_path),

        display

    )


    return display


# ================================================================
# 15. SAVE AND DISPLAY COMPLETE FRAME VISUALIZATION
# ================================================================

def save_frame_visualizations(

    frame_name,

    drone_image,

    satellite_image,

    drone_points,

    satellite_points,

    inlier_mask,

    gps_latitude,

    gps_longitude,

    estimated_latitude,

    estimated_longitude,

    estimated_roi_x,

    estimated_roi_y,

    localization_error,

    corrected_roi_x=None,

    corrected_roi_y=None,

    corrected_latitude=np.nan,

    corrected_longitude=np.nan,

    corrected_error=np.nan

):

    """
    Generate and save all visualization images for one frame.
    """

    frame_visual_dir = (

        VISUALIZATION_DIR /

        Path(frame_name).stem

    )

    frame_visual_dir.mkdir(
        parents=True,
        exist_ok=True
    )


    # ------------------------------------------------------------
    # 1. ORIGINAL DRONE IMAGE
    # ------------------------------------------------------------

    drone_path = (

        frame_visual_dir /

        "01_drone_image.jpg"

    )

    cv2.imwrite(

        str(drone_path),

        drone_image

    )


    # ------------------------------------------------------------
    # 2. ORIGINAL SATELLITE ROI
    # ------------------------------------------------------------

    roi_path = (

        frame_visual_dir /

        "02_satellite_roi.jpg"

    )

    cv2.imwrite(

        str(roi_path),

        satellite_image

    )


    # ------------------------------------------------------------
    # 3. TOTAL MATCHES
    # ------------------------------------------------------------

    total_matches_image = create_match_visualization(

        drone_image,

        satellite_image,

        drone_points,

        satellite_points,

        None,

        frame_visual_dir / "03_total_matches.jpg",

        f"Total RoMa Matches: {len(drone_points)}",

        match_color=(0, 255, 0),

        max_matches=VISUALIZATION_MAX_MATCHES

    )


    # ------------------------------------------------------------
    # 4. INLIER MATCHES
    # ------------------------------------------------------------

    inlier_matches_image = create_match_visualization(

        drone_image,

        satellite_image,

        drone_points,

        satellite_points,

        inlier_mask,

        frame_visual_dir / "04_inlier_matches.jpg",

        f"RANSAC Inliers: {np.count_nonzero(inlier_mask)}",

        match_color=(0, 255, 0)

    )


    # ------------------------------------------------------------
    # 5. OUTLIER MATCHES
    # ------------------------------------------------------------

    outlier_mask = ~inlier_mask

    outlier_matches_image = create_match_visualization(

        drone_image,

        satellite_image,

        drone_points,

        satellite_points,

        outlier_mask,

        frame_visual_dir / "05_outlier_matches.jpg",

        f"RANSAC Outliers: {np.count_nonzero(outlier_mask)}",

        match_color=(0, 0, 255)

    )


    # ------------------------------------------------------------
    # 6. GPS VS ESTIMATED POSITION
    # ------------------------------------------------------------

    position_image = create_position_visualization(

        satellite_image,

        estimated_roi_x,

        estimated_roi_y,

        gps_latitude,

        gps_longitude,

        estimated_latitude,

        estimated_longitude,

        localization_error,

        frame_visual_dir / "06_position_visualization.jpg",

        corrected_roi_x=corrected_roi_x,

        corrected_roi_y=corrected_roi_y,

        corrected_error=corrected_error

    )


    # ------------------------------------------------------------
    # 7. COMBINED VISUALIZATION DASHBOARD
    # ------------------------------------------------------------

    dashboard_path = (

        frame_visual_dir /

        "07_combined_dashboard.jpg"

    )


    fig, axes = plt.subplots(

        3,

        2,

        figsize=(20, 18)

    )


    # Drone image.
    axes[0, 0].imshow(

        cv2.cvtColor(
            drone_image,
            cv2.COLOR_BGR2RGB
        )

    )

    axes[0, 0].set_title(
        "Original Drone Image"
    )


    # Satellite ROI.
    axes[0, 1].imshow(

        cv2.cvtColor(
            satellite_image,
            cv2.COLOR_BGR2RGB
        )

    )

    axes[0, 1].set_title(
        "Satellite ROI"
    )


    # Total matches.
    axes[1, 0].imshow(

        cv2.cvtColor(
            total_matches_image,
            cv2.COLOR_BGR2RGB
        )

    )

    axes[1, 0].set_title(
        "Total RoMa Matches"
    )


    # Inliers.
    axes[1, 1].imshow(

        cv2.cvtColor(
            inlier_matches_image,
            cv2.COLOR_BGR2RGB
        )

    )

    axes[1, 1].set_title(
        "RANSAC Inlier Matches"
    )


    # Outliers.
    axes[2, 0].imshow(

        cv2.cvtColor(
            outlier_matches_image,
            cv2.COLOR_BGR2RGB
        )

    )

    axes[2, 0].set_title(
        "RANSAC Outlier Matches"
    )


    # Position.
    axes[2, 1].imshow(

        cv2.cvtColor(
            position_image,
            cv2.COLOR_BGR2RGB
        )

    )

    axes[2, 1].set_title(
        "GPS vs Estimated Position"
    )


    for ax in axes.ravel():

        ax.axis("off")


    fig.suptitle(

        f"{frame_name}\n"

        f"GPS: {gps_latitude:.7f}, {gps_longitude:.7f} | "

        f"Estimate: {estimated_latitude:.7f}, "
        f"{estimated_longitude:.7f} | "

        f"Error: {localization_error:.3f} m",

        fontsize=15

    )


    plt.tight_layout()

    fig.savefig(

        dashboard_path,

        dpi=120,

        bbox_inches="tight"

    )


    if DISPLAY_VISUALIZATIONS:

        plt.show()

    else:

        plt.close(fig)


    print("\nVisualization files saved:")

    print("  Drone image:", drone_path)

    print("  Satellite ROI:", roi_path)

    print(
        "  Total matches:",
        frame_visual_dir / "03_total_matches.jpg"
    )

    print(
        "  Inlier matches:",
        frame_visual_dir / "04_inlier_matches.jpg"
    )

    print(
        "  Outlier matches:",
        frame_visual_dir / "05_outlier_matches.jpg"
    )

    print(
        "  Position:",
        frame_visual_dir / "06_position_visualization.jpg"
    )

    print("  Dashboard:", dashboard_path)


# ================================================================
# 16. INITIALIZE RESULT STORAGE
# ================================================================

result_rows = []

timing_rows = []

experiment_start = time.perf_counter()


# ================================================================
# 17. OPEN SATELLITE MAP
# ================================================================

print("\nOpening satellite GeoTIFF...")

map_src = rasterio.open(MAP_PATH)

print("Map CRS:", map_src.crs)

print(
    "Map dimensions:",
    map_src.width,
    "x",
    map_src.height
)

print("Map opened successfully.")

# The complete 20 GB map is NOT loaded into RAM.
# Rasterio reads only the metadata needed for coordinate conversion.


# ================================================================
# 18. MULTIPLE-FRAME PROCESSING
# ================================================================

for frame_index, frame_path in enumerate(
    frame_files,
    start=1
):

    frame_start = time.perf_counter()

    frame_name = frame_path.name

    print("\n" + "=" * 65)

    print(
        f"FRAME {frame_index}/{TOTAL_FRAMES}: {frame_name}"
    )

    print("=" * 65)


    # ------------------------------------------------------------
    # INITIALIZE FRAME RESULTS
    # ------------------------------------------------------------

    result = {

        "Frame_Name": frame_name,

        "ROI_Name": "",

        "Status": "FAILED",

        "GPS_Latitude": np.nan,

        "GPS_Longitude": np.nan,

        "Estimated_Latitude": np.nan,

        "Estimated_Longitude": np.nan,

        "Relative_Altitude_m": np.nan,

        "Frame_Timestamp_sec": np.nan,

        "Roll_deg": np.nan,

        "Pitch_deg": np.nan,

        "Yaw_deg": np.nan,

        "IMU_Timestamp_sec": np.nan,

        "IMU_sync_difference_sec": np.nan,

        "IMU_Sync_Status": "NOT_PROCESSED",

        "Tilt_Displacement_East_m": np.nan,

        "Tilt_Displacement_North_m": np.nan,

        "Corrected_Latitude": np.nan,

        "Corrected_Longitude": np.nan,

        "Original_Error_m": np.nan,

        "Corrected_Error_m": np.nan,

        "Error_Improvement_m": np.nan,

        "Tilt_Correction_Status": "NOT_PROCESSED",

        "Total_Matches": 0,

        "Inliers": 0,

        "Outliers": 0,

        "Inlier_Percentage": np.nan,

        "East_Error_m": np.nan,

        "North_Error_m": np.nan,

        "Localization_Error_m": np.nan,

        "Error_Message": ""

    }


    timing = {

        "Frame_Name": frame_name,

        "Image_Load_sec": 0.0,

        "ROI_Load_sec": 0.0,

        "RoMa_Matching_Inference_sec": 0.0,

        "Match_Sampling_Conversion_sec": 0.0,

        "RANSAC_sec": 0.0,

        "Position_Estimation_sec": 0.0,

        "Error_Calculation_sec": 0.0,

        "Visualization_sec": 0.0,

        "Total_Frame_Processing_sec": 0.0

    }


    try:

        # --------------------------------------------------------
        # A. FIND CORRESPONDING ROI
        # --------------------------------------------------------

        if frame_name not in roi_lookup:

            raise ValueError(
                "Frame not found in ROI extraction summary."
            )


        roi_info = roi_lookup[frame_name]


        if roi_info["status"] != "SUCCESS":

            raise ValueError(
                "ROI extraction failed: "
                + str(roi_info["error"])
            )


        roi_path_value = roi_info["satellite_roi_path"]


        if (
            pd.isna(roi_path_value)
            or not str(roi_path_value).strip()
        ):

            roi_path = ROI_DIR / (
                Path(frame_name).stem + ".png"
            )

        else:

            roi_path = Path(str(roi_path_value))

            if not roi_path.is_absolute():

                roi_path = BASE_DIR / roi_path


        if not roi_path.exists():

            raise FileNotFoundError(
                f"ROI image not found: {roi_path}"
            )


        result["ROI_Name"] = roi_path.name


        # --------------------------------------------------------
        # B. GET GPS AND ALTITUDE
        # --------------------------------------------------------

        gps_lat = float(roi_info["latitude"])

        gps_lon = float(roi_info["longitude"])


        gps_sync_difference = float(
            roi_info["gps_sync_difference_sec"]
        )


        altitude = float(
            roi_info["relative_altitude_m"]
        )


        altitude_sync_difference = float(
            roi_info["altitude_sync_difference_sec"]
        )


        if (
            not np.isfinite(gps_lat)
            or not np.isfinite(gps_lon)
        ):

            raise ValueError("Invalid GPS coordinates.")


        if abs(gps_sync_difference) > GPS_SYNC_TOLERANCE:

            raise ValueError(
                "GPS synchronization exceeds tolerance."
            )


        if abs(altitude_sync_difference) > GPS_SYNC_TOLERANCE:

            raise ValueError(
                "Altitude synchronization exceeds tolerance."
            )


        result["GPS_Latitude"] = gps_lat

        result["GPS_Longitude"] = gps_lon

        result["Relative_Altitude_m"] = altitude

        # --------------------------------------------------------
        # B2. SYNCHRONIZE IMU ORIENTATION WITH THIS FRAME
        # --------------------------------------------------------

        frame_time_sec = frame_time_lookup.get(frame_name, np.nan)
        result["Frame_Timestamp_sec"] = frame_time_sec

        imu_orientation = None
        try:
            imu_orientation = get_nearest_imu_orientation(frame_time_sec)
            result["Roll_deg"] = imu_orientation["roll_deg"]
            result["Pitch_deg"] = imu_orientation["pitch_deg"]
            result["Yaw_deg"] = imu_orientation["yaw_deg"]
            result["IMU_Timestamp_sec"] = imu_orientation["imu_timestamp_sec"]
            result["IMU_sync_difference_sec"] = (
                imu_orientation["imu_sync_difference_sec"]
            )
            result["IMU_Sync_Status"] = "SUCCESS"
        except Exception as imu_error:
            result["IMU_Sync_Status"] = "FAILED: " + str(imu_error)
            print("IMU synchronization warning:", imu_error)

        # --------------------------------------------------------
        # C. LOAD DRONE IMAGE AND ROI IMAGE
        # --------------------------------------------------------

        image_load_start = time.perf_counter()


        drone_image = cv2.imread(

            str(frame_path),

            cv2.IMREAD_COLOR

        )


        if drone_image is None:

            raise ValueError("Unable to read drone image.")


        drone_height, drone_width = drone_image.shape[:2]


        timing["Image_Load_sec"] = (

            time.perf_counter() - image_load_start

        )


        roi_load_start = time.perf_counter()


        satellite_image = cv2.imread(

            str(roi_path),

            cv2.IMREAD_COLOR

        )


        if satellite_image is None:

            raise ValueError("Unable to read satellite ROI.")


        roi_height, roi_width = satellite_image.shape[:2]


        timing["ROI_Load_sec"] = (

            time.perf_counter() - roi_load_start

        )


        print(
            "Drone image:",
            drone_width,
            "x",
            drone_height
        )


        print(
            "Satellite ROI:",
            roi_width,
            "x",
            roi_height
        )


        # --------------------------------------------------------
        # D. ROMA MATCHING / INFERENCE
        # --------------------------------------------------------

        print("Running RoMa matching...")


        synchronize_device()

        roma_start = time.perf_counter()


        warp, certainty = roma_model.match(

            str(frame_path),

            str(roi_path)

        )


        synchronize_device()


        timing["RoMa_Matching_Inference_sec"] = (

            time.perf_counter() - roma_start

        )


        print(

            "RoMa matching completed:",

            round(
                timing["RoMa_Matching_Inference_sec"],
                4
            ),

            "seconds"

        )


        # --------------------------------------------------------
        # E. SAMPLE AND CONVERT MATCH COORDINATES
        # --------------------------------------------------------

        sampling_start = time.perf_counter()


        sampled_matches, sampled_certainty = roma_model.sample(

            warp,

            certainty,

            num=NUM_MATCHES

        )


        drone_points, satellite_points = (

            roma_model.to_pixel_coordinates(

                sampled_matches,

                drone_height,

                drone_width,

                roi_height,

                roi_width

            )

        )


        drone_points = to_numpy(
            drone_points
        ).reshape(-1, 2)


        satellite_points = to_numpy(
            satellite_points
        ).reshape(-1, 2)


        matches = np.concatenate(

            [
                drone_points,
                satellite_points
            ],

            axis=1

        )


        # --------------------------------------------------------
        # REMOVE INVALID MATCHES
        # --------------------------------------------------------

        valid_mask = np.isfinite(matches).all(axis=1)

        matches = matches[valid_mask]


        valid_mask = (

            (matches[:, 0] >= 0)

            & (matches[:, 0] < drone_width)

            & (matches[:, 1] >= 0)

            & (matches[:, 1] < drone_height)

            & (matches[:, 2] >= 0)

            & (matches[:, 2] < roi_width)

            & (matches[:, 3] >= 0)

            & (matches[:, 3] < roi_height)

        )


        matches = matches[valid_mask]


        total_matches = len(matches)


        result["Total_Matches"] = total_matches


        timing["Match_Sampling_Conversion_sec"] = (

            time.perf_counter() - sampling_start

        )


        print("Total valid matches:", total_matches)


        print(
            "Drone points shape:",
            drone_points.shape
        )


        print(
            "Satellite points shape:",
            satellite_points.shape
        )


        print(
            "Combined matches shape:",
            matches.shape
        )


        if total_matches < 4:

            raise ValueError(
                "Insufficient valid matches for homography."
            )


        # --------------------------------------------------------
        # F. RANSAC HOMOGRAPHY
        # --------------------------------------------------------

        print("Calculating RANSAC inliers and outliers...")


        ransac_start = time.perf_counter()


        # IMPORTANT:
        # These are the filtered points used by RANSAC.
        # The same arrays are used for visualization.

        drone_points = matches[:, :2].astype(
            np.float32
        )


        satellite_points = matches[:, 2:].astype(
            np.float32
        )


        homography, mask = cv2.findHomography(

            drone_points,

            satellite_points,

            cv2.RANSAC,

            RANSAC_THRESHOLD,

            maxIters=RANSAC_ITERATIONS,

            confidence=RANSAC_CONFIDENCE

        )


        timing["RANSAC_sec"] = (

            time.perf_counter() - ransac_start

        )


        if homography is None or mask is None:

            raise ValueError(
                "RANSAC homography estimation failed."
            )


        inlier_mask = mask.ravel().astype(bool)


        inliers = int(
            np.count_nonzero(inlier_mask)
        )


        outliers = int(
            total_matches - inliers
        )


        result["Inliers"] = inliers

        result["Outliers"] = outliers


        result["Inlier_Percentage"] = (

            inliers / total_matches * 100.0

        )


        print("Total matches:", total_matches)

        print("Inliers:", inliers)

        print("Outliers:", outliers)

        print(

            "Inlier percentage:",

            round(result["Inlier_Percentage"], 2),

            "%"

        )


        # --------------------------------------------------------
        # G. ESTIMATE DRONE POSITION IN SATELLITE ROI
        # --------------------------------------------------------

        print("Estimating drone position...")


        position_start = time.perf_counter()


        # Center of drone image.

        drone_center = np.array(

            [[

                [

                    (drone_width - 1) / 2.0,

                    (drone_height - 1) / 2.0

                ]

            ]],

            dtype=np.float32

        )


        # Project drone center into satellite ROI.

        estimated_roi_position = cv2.perspectiveTransform(

            drone_center,

            homography

        )


        estimated_roi_x = float(

            estimated_roi_position[0, 0, 0]

        )


        estimated_roi_y = float(

            estimated_roi_position[0, 0, 1]

        )


        if not (

            0 <= estimated_roi_x < roi_width

            and

            0 <= estimated_roi_y < roi_height

        ):

            raise ValueError(
                "Estimated position falls outside satellite ROI."
            )


        # --------------------------------------------------------
        # H. ROI PIXEL TO ORIGINAL MAP PIXEL
        # --------------------------------------------------------

        gps_row = float(roi_info["gps_row"])

        gps_col = float(roi_info["gps_col"])


        # ROI was extracted around the GPS map pixel.

        roi_row_start = (

            gps_row - (roi_height - 1) / 2.0

        )


        roi_col_start = (

            gps_col - (roi_width - 1) / 2.0

        )


        map_row = roi_row_start + estimated_roi_y

        map_col = roi_col_start + estimated_roi_x


        if not (

            0 <= map_row < map_src.height

            and

            0 <= map_col < map_src.width

        ):

            raise ValueError(
                "Estimated map pixel is outside GeoTIFF bounds."
            )


        # --------------------------------------------------------
        # I. MAP PIXEL TO LATITUDE / LONGITUDE
        # --------------------------------------------------------

        estimated_lon, estimated_lat = map_src.xy(

            map_row,

            map_col

        )


        # Convert if the map is not already EPSG:4326.

        if map_src.crs.to_epsg() != 4326:

            from rasterio.warp import transform


            transformed_x, transformed_y = transform(

                map_src.crs,

                "EPSG:4326",

                [estimated_lon],

                [estimated_lat]

            )


            estimated_lon = transformed_x[0]

            estimated_lat = transformed_y[0]


        estimated_lat = float(estimated_lat)

        estimated_lon = float(estimated_lon)


        result["Estimated_Latitude"] = estimated_lat

        result["Estimated_Longitude"] = estimated_lon


        timing["Position_Estimation_sec"] = (

            time.perf_counter() - position_start

        )


        print("Estimated latitude:", estimated_lat)

        print("Estimated longitude:", estimated_lon)


        # --------------------------------------------------------
        # J. CALCULATE LOCALIZATION ERROR
        # --------------------------------------------------------

        error_start = time.perf_counter()


        east_error, north_error, horizontal_error = (

            calculate_localization_error(

                gps_lat,

                gps_lon,

                estimated_lat,

                estimated_lon

            )

        )


        result["East_Error_m"] = east_error

        result["North_Error_m"] = north_error

        result["Localization_Error_m"] = horizontal_error

        result["Original_Error_m"] = horizontal_error


        #___________________
        #added
        #______________


        # --------------------------------------------------------
        # J2. IMU-BASED TILT CORRECTION
        # Apply only if original RoMa error > 9 metres
        # --------------------------------------------------------

        ERROR_THRESHOLD = 9.0

        corrected_lat = np.nan
        corrected_lon = np.nan
        corrected_roi_x = None
        corrected_roi_y = None
        corrected_error = np.nan

        if horizontal_error > ERROR_THRESHOLD:

            print(
               f"Original error {horizontal_error:.3f} m > "
               f"{ERROR_THRESHOLD} m. Applying tilt correction..."
            )

            if imu_orientation is not None:
               try:
                   tilt_east_m, tilt_north_m = calculate_tilt_displacement_enu(
                      altitude,
                      imu_orientation["roll_deg"],
                      imu_orientation["pitch_deg"],
                      imu_orientation["yaw_deg"]
                   )

                   # Calculate corrected position
                   corrected_lat, corrected_lon = offset_latlon_by_enu(
                      estimated_lat,
                      estimated_lon,
                      -tilt_east_m,
                      -tilt_north_m
                   )

                   # Calculate corrected error
                   _, _, corrected_error = calculate_localization_error(
                      gps_lat, gps_lon, corrected_lat, corrected_lon
                   )

                   result["Tilt_Displacement_East_m"] = tilt_east_m
                   result["Tilt_Displacement_North_m"] = tilt_north_m
                   result["Corrected_Latitude"] = corrected_lat
                   result["Corrected_Longitude"] = corrected_lon
                   result["Corrected_Error_m"] = corrected_error
                   result["Error_Improvement_m"] = (
                       horizontal_error - corrected_error
                   )

                   result["Tilt_Correction_Status"] = "SUCCESS"

                   # Convert corrected WGS84 coordinate back to map CRS and ROI
                   corrected_map_x = corrected_lon
                   corrected_map_y = corrected_lat

                   if map_src.crs.to_epsg() != 4326:
                       from rasterio.warp import transform

                       corrected_x_values, corrected_y_values = transform(
                           "EPSG:4326", map_src.crs,
                           [corrected_lon], [corrected_lat]
                       )

                       corrected_map_x = corrected_x_values[0]
                       corrected_map_y = corrected_y_values[0]
   
                   corrected_map_row, corrected_map_col = map_src.index(
                       corrected_map_x, corrected_map_y
                   )
  
                   corrected_roi_x = corrected_map_col - roi_col_start
                   corrected_roi_y = corrected_map_row - roi_row_start

                   print(
                       "Tilt displacement (E, N):",
                       f"{tilt_east_m:.3f}, {tilt_north_m:.3f} m"
                   )

                   print(
                        "Corrected position:",
                        f"{corrected_lat:.8f}, {corrected_lon:.8f}"
                   )

                   print(
                        "Original / corrected error:",
                        f"{horizontal_error:.3f} / {corrected_error:.3f} m"
                   )

               except Exception as correction_error:
                   result["Tilt_Correction_Status"] = (
                       "FAILED: " + str(correction_error)
                   )
                   print("Tilt correction warning:", correction_error)

            else:
                 result["Tilt_Correction_Status"] = (
                     "SKIPPED: IMU orientation unavailable"
                 )

        else:

            # Original error is 9 metres or less.
            # Keep original RoMa position without tilt correction.

            corrected_lat = estimated_lat
            corrected_lon = estimated_lon
            corrected_error = horizontal_error
  
            result["Corrected_Latitude"] = corrected_lat
            result["Corrected_Longitude"] = corrected_lon
            result["Corrected_Error_m"] = corrected_error
            result["Error_Improvement_m"] = 0.0

            result["Tilt_Correction_Status"] = (
               "SKIPPED: Original error <= 9 m"
            )

            print(
               f"Original error {horizontal_error:.3f} m <= "
               f"{ERROR_THRESHOLD} m. Tilt correction skipped."
            )


        # --------------------------------------------------------
        # K. FRAME SUCCESS
        # --------------------------------------------------------

        result["Status"] = "SUCCESS"


        # --------------------------------------------------------
        # L. GENERATE ALL VISUALIZATIONS
        # --------------------------------------------------------

        print("\nGenerating frame visualizations...")


        visualization_start = time.perf_counter()


        save_frame_visualizations(

            frame_name,

            drone_image,

            satellite_image,

            drone_points,

            satellite_points,

            inlier_mask,

            gps_lat,

            gps_lon,

            estimated_lat,

            estimated_lon,

            estimated_roi_x,

            estimated_roi_y,

            horizontal_error,

            corrected_roi_x=corrected_roi_x,

            corrected_roi_y=corrected_roi_y,

            corrected_latitude=corrected_lat,

            corrected_longitude=corrected_lon,

            corrected_error=corrected_error

        )


        timing["Visualization_sec"] = (

            time.perf_counter() - visualization_start

        )


        print(
            "Visualization time:",
            round(timing["Visualization_sec"], 4),
            "seconds"
        )


    except Exception as error:

        result["Status"] = "FAILED"

        result["Error_Message"] = str(error)

        print("\nFRAME FAILED:", error)


    finally:

        # --------------------------------------------------------
        # M. TOTAL FRAME PROCESSING TIME
        # --------------------------------------------------------

        timing["Total_Frame_Processing_sec"] = (

            time.perf_counter() - frame_start

        )


        result_rows.append(result)

        timing_rows.append(timing)


    print(

        "Total frame processing:",

        round(

            timing["Total_Frame_Processing_sec"],

            4

        ),

        "seconds"

    )


    # ------------------------------------------------------------
    # N. SAVE CHECKPOINTS
    # ------------------------------------------------------------

    if frame_index % CHECKPOINT_EVERY == 0:

        pd.DataFrame(result_rows).to_csv(

            RESULT_CSV,

            index=False

        )


        pd.DataFrame(timing_rows).to_csv(

            TIMING_CSV,

            index=False

        )


        print("\nCheckpoint saved at frame:", frame_index)


# ================================================================
# 19. CLOSE MAP
# ================================================================

map_src.close()


# ================================================================
# 20. SAVE FINAL RESULT CSV
# ================================================================

results_df = pd.DataFrame(result_rows)

timings_df = pd.DataFrame(timing_rows)


results_df.to_csv(

    RESULT_CSV,

    index=False

)


timings_df.to_csv(

    TIMING_CSV,

    index=False

)


# ================================================================
# 21. OVERALL PERFORMANCE SUMMARY
# ================================================================
# ROMA MULTIPLE-FRAME SATELLITE MAP MATCHING
#
# Features:
# 1. RoMa matching
# 2. RANSAC homography
# 3. Inlier and outlier calculation
# 4. Drone position estimation
# 5. GPS localization error
# 6. Processing time measurement
# 7. Drone and satellite ROI visualization
# 8. Total matches visualization
# 9. Inlier matches visualization
# 10. Outlier matches visualization
# 11. GPS vs estimated position visualization
# 12. Combined visualization dashboard
# 13. CSV result and performance reports
# ================================================================


# ================================================================
# 1. IMPORT LIBRARIES
# ================================================================

import os
import time
import cv2
import torch
import numpy as np
import pandas as pd
import rasterio
import matplotlib.pyplot as plt

from pathlib import Path
from datetime import datetime
from romatch import roma_outdoor


# ================================================================
# 2. CONFIGURATION
# ================================================================

BASE_DIR = Path(
    "/home/sandiya/raw_data/extracted_20261105"
)

FRAME_DIR = BASE_DIR / "selected_frames_data"

ROI_DIR = BASE_DIR / "satellite_rois"

MAP_PATH = (
    BASE_DIR / "19gb_map" / "r2_map_tiff.tif"
)

ROI_SUMMARY_PATH = (
    BASE_DIR / "roi_extraction_summary.csv"
)

FRAME_TIMESTAMP_PATH = (
    BASE_DIR / "frame_timestamps.csv"
)

GPS_PATH = (
    BASE_DIR / "gps.csv"
)

ALTITUDE_PATH = (
    BASE_DIR / "relative_altitude.csv"
)

# IMU orientation extracted from the same ROS bag.
IMU_ORIENTATION_PATH = (
    BASE_DIR / "imu_orientation.csv"
)


# ================================================================
# 3. OUTPUT DIRECTORIES
# ================================================================

OUTPUT_DIR = BASE_DIR / "roma_batch_results"

RESULT_DIR = OUTPUT_DIR / "results"

PERFORMANCE_DIR = OUTPUT_DIR / "performance"

MATCHING_DIR = OUTPUT_DIR / "matching_images"

VISUALIZATION_DIR = OUTPUT_DIR / "visualizations"


for folder in [
    OUTPUT_DIR,
    RESULT_DIR,
    PERFORMANCE_DIR,
    MATCHING_DIR,
    VISUALIZATION_DIR
]:
    folder.mkdir(parents=True, exist_ok=True)


RESULT_CSV = (
    RESULT_DIR / "roma_localization_results.csv"
)

TIMING_CSV = (
    RESULT_DIR / "roma_processing_times.csv"
)

SUMMARY_CSV = (
    RESULT_DIR / "roma_overall_summary.csv"
)


# ================================================================
# 4. ROMA PARAMETERS
# ================================================================

NUM_MATCHES = 5000

RANSAC_THRESHOLD = 8.0

RANSAC_ITERATIONS = 10000

RANSAC_CONFIDENCE = 0.999

GPS_SYNC_TOLERANCE = 0.5

IMU_SYNC_TOLERANCE = 0.5

MAX_TILT_FROM_VERTICAL_DEG = 80.0

USE_CUSTOM_CORR = False

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"



MAX_FRAMES = 100

CHECKPOINT_EVERY = 10



DISPLAY_VISUALIZATIONS = True

VISUALIZATION_MAX_WIDTH = 1200

VISUALIZATION_MAX_HEIGHT = 700

VISUALIZATION_MAX_MATCHES = None


print("=" * 65)
print("ROMA MULTIPLE-FRAME SMM")
print("=" * 65)

print("Device:", DEVICE)

if DEVICE == "cuda":
    print("GPU:", torch.cuda.get_device_name(0))

print("Frames directory:", FRAME_DIR)
print("ROI directory:", ROI_DIR)
print("Satellite map:", MAP_PATH)

print("Requested matches:", NUM_MATCHES)

print("Visualization directory:", VISUALIZATION_DIR)
print("IMU orientation CSV:", IMU_ORIENTATION_PATH)
print("IMU sync tolerance:", IMU_SYNC_TOLERANCE, "seconds")
print("Tilt correction assumes standard ROS ENU/FLU Euler angles.")
print("=" * 65)


# ================================================================
# 6. VERIFY INPUT FILES
# ================================================================

required_files = [
    FRAME_DIR,
    ROI_DIR,
    MAP_PATH,
    ROI_SUMMARY_PATH,
    FRAME_TIMESTAMP_PATH,
    GPS_PATH,
    ALTITUDE_PATH,
    IMU_ORIENTATION_PATH
]

for path in required_files:

    if not path.exists():

        raise FileNotFoundError(
            f"Required input not found: {path}"
        )

print("\nAll input paths verified!")


# ================================================================
# 7. READ CSV FILES
# ================================================================

print("\nReading CSV files...")

roi_df = pd.read_csv(ROI_SUMMARY_PATH)

frame_timestamp_df = pd.read_csv(
    FRAME_TIMESTAMP_PATH
)

gps_df = pd.read_csv(GPS_PATH)

altitude_df = pd.read_csv(ALTITUDE_PATH)

imu_df = pd.read_csv(IMU_ORIENTATION_PATH)


print("ROI summary rows:", len(roi_df))

print("Frame timestamp rows:", len(frame_timestamp_df))

print("GPS rows:", len(gps_df))

print("Relative altitude rows:", len(altitude_df))
print("IMU orientation rows:", len(imu_df))


# ================================================================
# 8. PREPARE FRAME TIMESTAMP LOOKUP
# ================================================================

frame_timestamp_df["frame_timestamp_ns"] = (

    pd.to_numeric(
        frame_timestamp_df["frame_timestamp_sec"]
    ) * 1_000_000_000

    +

    pd.to_numeric(
        frame_timestamp_df["header_timestamp_nanosec"]
    )
)

timestamp_lookup = {

    str(row["frame_filename"]): int(
        row["frame_timestamp_ns"]
    )

    for _, row in frame_timestamp_df.iterrows()

}

frame_timestamp_df["frame_time_sec"] = (
    pd.to_numeric(frame_timestamp_df["frame_timestamp_sec"], errors="coerce")
    + pd.to_numeric(
        frame_timestamp_df["header_timestamp_nanosec"], errors="coerce"
    ) / 1e9
)

frame_time_lookup = {
    str(row["frame_filename"]): float(row["frame_time_sec"])
    for _, row in frame_timestamp_df.iterrows()
    if pd.notna(row["frame_time_sec"])
}

required_imu_columns = [
    "header_timestamp_sec", "roll_deg", "pitch_deg", "yaw_deg"
]
missing_imu_columns = [
    column for column in required_imu_columns
    if column not in imu_df.columns
]
if missing_imu_columns:
    raise ValueError(
        f"Missing required IMU columns: {missing_imu_columns}"
    )

for column in required_imu_columns:
    imu_df[column] = pd.to_numeric(imu_df[column], errors="coerce")

imu_df = imu_df.dropna(subset=required_imu_columns).copy()
imu_df = imu_df.sort_values("header_timestamp_sec").reset_index(drop=True)

if imu_df.empty:
    raise ValueError("No valid timestamp/roll/pitch/yaw rows in IMU CSV.")

imu_times = imu_df["header_timestamp_sec"].to_numpy(dtype=np.float64)

print(
    "IMU timestamp coverage:",
    f"{imu_times[0]:.6f} to {imu_times[-1]:.6f}"
)


# ================================================================
# 9. PREPARE ROI LOOKUP
# ================================================================

roi_df["filename"] = (
    roi_df["filename"].fillna("").astype(str)
)

roi_lookup = {

    row["filename"]: row

    for _, row in roi_df.iterrows()

    if row["filename"] != ""

}


# ================================================================
# 10. GET FRAME LIST
# ================================================================

frame_files = sorted(

    list(FRAME_DIR.glob("*.jpg"))

    +

    list(FRAME_DIR.glob("*.jpeg"))

    +

    list(FRAME_DIR.glob("*.png"))

)

if MAX_FRAMES is not None:

    frame_files = frame_files[:MAX_FRAMES]


TOTAL_FRAMES = len(frame_files)

print("\nTotal frames selected:", TOTAL_FRAMES)

if TOTAL_FRAMES == 0:

    raise RuntimeError("No drone frames found!")


# ================================================================
# 11. LOAD ROMA MODEL ONLY ONCE
# ================================================================

print("\nLoading RoMa Outdoor model...")

if DEVICE == "cuda":

    torch.cuda.synchronize()

model_load_start = time.perf_counter()


roma_model = roma_outdoor(

    device=DEVICE,

    use_custom_corr=USE_CUSTOM_CORR

)


if DEVICE == "cuda":

    torch.cuda.synchronize()


MODEL_INITIALIZATION_TIME = (
    time.perf_counter() - model_load_start
)


print("\nRoMa model loaded successfully!")

print(
    "Model initialization time:",
    round(MODEL_INITIALIZATION_TIME, 4),
    "seconds"
)


# ================================================================
# 12. HELPER FUNCTIONS
# ================================================================

def synchronize_device():

    if DEVICE == "cuda":

        torch.cuda.synchronize()


def to_numpy(data):

    if torch.is_tensor(data):

        data = data.detach().cpu().numpy()

    return np.asarray(data)


def calculate_localization_error(
    gps_lat,
    gps_lon,
    estimated_lat,
    estimated_lon
):

    """
    Calculate east, north and horizontal localization error.

    Positive east = estimated position east of GPS.
    Positive north = estimated position north of GPS.
    """

    mean_lat = np.radians(
        (gps_lat + estimated_lat) / 2.0
    )

    east_error = (

        (estimated_lon - gps_lon)

        * 111320.0

        * np.cos(mean_lat)

    )

    north_error = (

        (estimated_lat - gps_lat)

        * 110574.0

    )

    horizontal_error = np.sqrt(

        east_error ** 2

        +

        north_error ** 2

    )

    return (
        east_error,
        north_error,
        horizontal_error
    )


def get_nearest_imu_orientation(frame_time_sec):
    """
    Return nearest IMU roll/pitch/yaw sample for a frame timestamp.
    No extrapolation is performed outside the IMU time range.
    """
    if not np.isfinite(frame_time_sec):
        raise ValueError("Frame timestamp is not finite.")

    insert_pos = int(np.searchsorted(imu_times, frame_time_sec))

    candidates = []
    if insert_pos < len(imu_times):
        candidates.append(insert_pos)
    if insert_pos > 0:
        candidates.append(insert_pos - 1)

    if not candidates:
        raise ValueError("No IMU samples are available.")

    best_idx = min(
        candidates,
        key=lambda idx: abs(imu_times[idx] - frame_time_sec)
    )

    difference = float(imu_times[best_idx] - frame_time_sec)

    if abs(difference) > IMU_SYNC_TOLERANCE:
        raise ValueError(
            f"Nearest IMU sample is outside tolerance: "
            f"{difference:.6f} seconds"
        )

    sample = imu_df.iloc[best_idx]

    return {
        "roll_deg": float(sample["roll_deg"]),
        "pitch_deg": float(sample["pitch_deg"]),
        "yaw_deg": float(sample["yaw_deg"]),
        "imu_timestamp_sec": float(sample["header_timestamp_sec"]),
        "imu_sync_difference_sec": difference
    }


def calculate_tilt_displacement_enu(
    altitude_m, roll_deg, pitch_deg, yaw_deg
):
    values = np.asarray(
        [altitude_m, roll_deg, pitch_deg, yaw_deg], dtype=np.float64
    )
    if not np.isfinite(values).all():
        raise ValueError("Non-finite altitude or IMU orientation.")
    if altitude_m <= 0:
        raise ValueError(
            "Relative altitude must be positive for tilt correction."
        )

    roll = np.radians(roll_deg)
    pitch = np.radians(pitch_deg)
    yaw = np.radians(yaw_deg)

    # Body-down camera ray [0, 0, -1] rotated into ENU by Rz(yaw)Ry(pitch)Rx(roll).
    ray_east = (
        -np.cos(yaw) * np.sin(pitch)
        - np.sin(yaw) * np.sin(roll) * np.cos(pitch)
    )
    ray_north = (
        -np.sin(yaw) * np.sin(pitch)
        + np.cos(yaw) * np.sin(roll) * np.cos(pitch)
    )
    ray_up = -np.cos(roll) * np.cos(pitch)

    if ray_up >= 0:
        raise ValueError(
            "Camera centre ray does not point toward the ground."
        )

    tilt_from_vertical = np.degrees(
        np.arccos(np.clip(-ray_up, -1.0, 1.0))
    )
    if tilt_from_vertical > MAX_TILT_FROM_VERTICAL_DEG:
        raise ValueError(
            f"Tilt {tilt_from_vertical:.2f} degrees exceeds configured "
            f"limit {MAX_TILT_FROM_VERTICAL_DEG:.2f} degrees."
        )

    # Intersect the ray from camera height altitude_m with local z=0 plane.
    ray_parameter = altitude_m / (-ray_up)
    east_displacement = ray_parameter * ray_east
    north_displacement = ray_parameter * ray_north

    return float(east_displacement), float(north_displacement)


def offset_latlon_by_enu(latitude, longitude, east_m, north_m):
    """Apply a small local ENU offset to WGS84 latitude/longitude."""
    latitude_rad = np.radians(latitude)
    cos_lat = np.cos(latitude_rad)
    if abs(cos_lat) < 1e-8:
        raise ValueError("Longitude correction is unstable near the poles.")

    corrected_latitude = latitude + north_m / 110574.0
    corrected_longitude = longitude + east_m / (
        111320.0 * cos_lat
    )
    return float(corrected_latitude), float(corrected_longitude)


# ================================================================
# 13. MATCH VISUALIZATION FUNCTION
# ================================================================

def create_match_visualization(
    drone_image,
    satellite_image,
    drone_points,
    satellite_points,
    selected_mask,
    output_path,
    title,
    match_color=(0, 255, 0),
    max_matches=None
):


    drone_height, drone_width = drone_image.shape[:2]

    roi_height, roi_width = satellite_image.shape[:2]


    # ------------------------------------------------------------
    # SELECT MATCHES
    # ------------------------------------------------------------

    if selected_mask is None:

        selected_mask = np.ones(
            len(drone_points),
            dtype=bool
        )

    selected_mask = np.asarray(
        selected_mask
    ).reshape(-1).astype(bool)


    selected_drone = drone_points[selected_mask]

    selected_satellite = satellite_points[selected_mask]


    # ------------------------------------------------------------
    # LIMIT MATCHES IF REQUESTED
    # ------------------------------------------------------------

    if (
        max_matches is not None
        and len(selected_drone) > max_matches
    ):

        indices = np.linspace(
            0,
            len(selected_drone) - 1,
            max_matches,
            dtype=int
        )

        selected_drone = selected_drone[indices]

        selected_satellite = selected_satellite[indices]


    # ------------------------------------------------------------
    # RESIZE IMAGES FOR VISUALIZATION
    # ------------------------------------------------------------

    drone_scale = min(

        VISUALIZATION_MAX_WIDTH / drone_width,

        VISUALIZATION_MAX_HEIGHT / drone_height,

        1.0

    )

    roi_scale = min(

        VISUALIZATION_MAX_WIDTH / roi_width,

        VISUALIZATION_MAX_HEIGHT / roi_height,

        1.0

    )


    drone_display = cv2.resize(

        drone_image,

        None,

        fx=drone_scale,

        fy=drone_scale,

        interpolation=cv2.INTER_AREA

    )


    satellite_display = cv2.resize(

        satellite_image,

        None,

        fx=roi_scale,

        fy=roi_scale,

        interpolation=cv2.INTER_AREA

    )


    # ------------------------------------------------------------
    # CREATE KEYPOINTS
    # ------------------------------------------------------------

    drone_keypoints = [

        cv2.KeyPoint(

            float(point[0] * drone_scale),

            float(point[1] * drone_scale),

            4

        )

        for point in selected_drone

    ]


    satellite_keypoints = [

        cv2.KeyPoint(

            float(point[0] * roi_scale),

            float(point[1] * roi_scale),

            4

        )

        for point in selected_satellite

    ]


    # ------------------------------------------------------------
    # CREATE MATCH OBJECTS
    # ------------------------------------------------------------

    match_objects = [

        cv2.DMatch(i, i, 0)

        for i in range(len(drone_keypoints))

    ]


    # ------------------------------------------------------------
    # DRAW MATCHES
    # ------------------------------------------------------------

    match_image = cv2.drawMatches(

        drone_display,

        drone_keypoints,

        satellite_display,

        satellite_keypoints,

        match_objects,

        None,

        matchColor=match_color,

        singlePointColor=(255, 0, 0),

        flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS

    )


    # Add title.
    cv2.putText(

        match_image,

        title,

        (20, 40),

        cv2.FONT_HERSHEY_SIMPLEX,

        1.0,

        (255, 255, 255),

        2,

        cv2.LINE_AA

    )


    cv2.imwrite(
        str(output_path),
        match_image
    )

    return match_image


# ================================================================
# 14. POSITION VISUALIZATION FUNCTION
# ================================================================

def create_position_visualization(

    satellite_image,

    estimated_roi_x,

    estimated_roi_y,

    gps_latitude,

    gps_longitude,

    estimated_latitude,

    estimated_longitude,

    localization_error,

    output_path,

    corrected_roi_x=None,

    corrected_roi_y=None,

    corrected_error=None

):

   
    display = satellite_image.copy()

    roi_height, roi_width = display.shape[:2]


    # GPS position is the ROI center under the existing
    # centered-ROI coordinate calculation.

    gps_x = int(round((roi_width - 1) / 2.0))

    gps_y = int(round((roi_height - 1) / 2.0))


    estimated_x = int(round(estimated_roi_x))

    estimated_y = int(round(estimated_roi_y))


    # ------------------------------------------------------------
    # GPS POSITION
    # ------------------------------------------------------------

    cv2.drawMarker(

        display,

        (gps_x, gps_y),

        (0, 255, 0),

        markerType=cv2.MARKER_CROSS,

        markerSize=100,

        thickness=12

    )


    # ------------------------------------------------------------
    # ESTIMATED POSITION
    # ------------------------------------------------------------

    cv2.drawMarker(

        display,

        (estimated_x, estimated_y),

        (0, 0, 255),

        markerType=cv2.MARKER_TILTED_CROSS,

        markerSize=100,

        thickness=12

    )


    # ------------------------------------------------------------
    # TILT-CORRECTED POSITION
    # ------------------------------------------------------------

    corrected_point_valid = (
        corrected_roi_x is not None
        and corrected_roi_y is not None
        and np.isfinite(corrected_roi_x)
        and np.isfinite(corrected_roi_y)
        and 0 <= corrected_roi_x < roi_width
        and 0 <= corrected_roi_y < roi_height
    )

    if corrected_point_valid:
        corrected_x = int(round(corrected_roi_x))
        corrected_y = int(round(corrected_roi_y))

        cv2.drawMarker(
            display,
            (corrected_x, corrected_y),
            (0, 165, 255),
            markerType=cv2.MARKER_DIAMOND,
            markerSize=100,
            thickness=12
        )

        cv2.line(
            display,
            (estimated_x, estimated_y),
            (corrected_x, corrected_y),
            (0, 165, 255),
            6
        )

    # Legend.
    cv2.putText(
        display, "GPS", (30, 55),
        cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 255, 0), 3
    )
    cv2.putText(
        display, "RoMa", (30, 105),
        cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 0, 255), 3
    )
    if corrected_point_valid:
        cv2.putText(
            display, "Tilt corrected", (30, 155),
            cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 165, 255), 3
        )

    # ------------------------------------------------------------
    # CONNECT GPS AND ESTIMATED POSITION
    # ------------------------------------------------------------

    cv2.line(

        display,

        (gps_x, gps_y),

        (estimated_x, estimated_y),

        (255, 255, 0),

        8

    )


    # ------------------------------------------------------------
    # RESIZE FOR DISPLAY
    # ------------------------------------------------------------

    scale = min(

        VISUALIZATION_MAX_WIDTH / roi_width,

        VISUALIZATION_MAX_HEIGHT / roi_height,

        1.0

    )


    display = cv2.resize(

        display,

        None,

        fx=scale,

        fy=scale,

        interpolation=cv2.INTER_AREA

    )


    cv2.imwrite(

        str(output_path),

        display

    )


    return display


# ================================================================
# 15. SAVE AND DISPLAY COMPLETE FRAME VISUALIZATION
# ================================================================

def save_frame_visualizations(

    frame_name,

    drone_image,

    satellite_image,

    drone_points,

    satellite_points,

    inlier_mask,

    gps_latitude,

    gps_longitude,

    estimated_latitude,

    estimated_longitude,

    estimated_roi_x,

    estimated_roi_y,

    localization_error,

    corrected_roi_x=None,

    corrected_roi_y=None,

    corrected_latitude=np.nan,

    corrected_longitude=np.nan,

    corrected_error=np.nan

):

 

    frame_visual_dir = (

        VISUALIZATION_DIR /

        Path(frame_name).stem

    )

    frame_visual_dir.mkdir(
        parents=True,
        exist_ok=True
    )


    # ------------------------------------------------------------
    # 1. ORIGINAL DRONE IMAGE
    # ------------------------------------------------------------

    drone_path = (

        frame_visual_dir /

        "01_drone_image.jpg"

    )

    cv2.imwrite(

        str(drone_path),

        drone_image

    )


    # ------------------------------------------------------------
    # 2. ORIGINAL SATELLITE ROI
    # ------------------------------------------------------------

    roi_path = (

        frame_visual_dir /

        "02_satellite_roi.jpg"

    )

    cv2.imwrite(

        str(roi_path),

        satellite_image

    )


    # ------------------------------------------------------------
    # 3. TOTAL MATCHES
    # ------------------------------------------------------------

    total_matches_image = create_match_visualization(

        drone_image,

        satellite_image,

        drone_points,

        satellite_points,

        None,

        frame_visual_dir / "03_total_matches.jpg",

        f"Total RoMa Matches: {len(drone_points)}",

        match_color=(0, 255, 0),

        max_matches=VISUALIZATION_MAX_MATCHES

    )


    # ------------------------------------------------------------
    # 4. INLIER MATCHES
    # ------------------------------------------------------------

    inlier_matches_image = create_match_visualization(

        drone_image,

        satellite_image,

        drone_points,

        satellite_points,

        inlier_mask,

        frame_visual_dir / "04_inlier_matches.jpg",

        f"RANSAC Inliers: {np.count_nonzero(inlier_mask)}",

        match_color=(0, 255, 0)

    )


    # ------------------------------------------------------------
    # 5. OUTLIER MATCHES
    # ------------------------------------------------------------

    outlier_mask = ~inlier_mask

    outlier_matches_image = create_match_visualization(

        drone_image,

        satellite_image,

        drone_points,

        satellite_points,

        outlier_mask,

        frame_visual_dir / "05_outlier_matches.jpg",

        f"RANSAC Outliers: {np.count_nonzero(outlier_mask)}",

        match_color=(0, 0, 255)

    )


    # ------------------------------------------------------------
    # 6. GPS VS ESTIMATED POSITION
    # ------------------------------------------------------------

    position_image = create_position_visualization(

        satellite_image,

        estimated_roi_x,

        estimated_roi_y,

        gps_latitude,

        gps_longitude,

        estimated_latitude,

        estimated_longitude,

        localization_error,

        frame_visual_dir / "06_position_visualization.jpg",

        corrected_roi_x=corrected_roi_x,

        corrected_roi_y=corrected_roi_y,

        corrected_error=corrected_error

    )


    # ------------------------------------------------------------
    # 7. COMBINED VISUALIZATION DASHBOARD
    # ------------------------------------------------------------

    dashboard_path = (

        frame_visual_dir /

        "07_combined_dashboard.jpg"

    )


    fig, axes = plt.subplots(

        3,

        2,

        figsize=(20, 18)

    )


    # Drone image.
    axes[0, 0].imshow(

        cv2.cvtColor(
            drone_image,
            cv2.COLOR_BGR2RGB
        )

    )

    axes[0, 0].set_title(
        "Original Drone Image"
    )


    # Satellite ROI.
    axes[0, 1].imshow(

        cv2.cvtColor(
            satellite_image,
            cv2.COLOR_BGR2RGB
        )

    )

    axes[0, 1].set_title(
        "Satellite ROI"
    )


    # Total matches.
    axes[1, 0].imshow(

        cv2.cvtColor(
            total_matches_image,
            cv2.COLOR_BGR2RGB
        )

    )

    axes[1, 0].set_title(
        "Total RoMa Matches"
    )


    # Inliers.
    axes[1, 1].imshow(

        cv2.cvtColor(
            inlier_matches_image,
            cv2.COLOR_BGR2RGB
        )

    )

    axes[1, 1].set_title(
        "RANSAC Inlier Matches"
    )


    # Outliers.
    axes[2, 0].imshow(

        cv2.cvtColor(
            outlier_matches_image,
            cv2.COLOR_BGR2RGB
        )

    )

    axes[2, 0].set_title(
        "RANSAC Outlier Matches"
    )


    # Position.
    axes[2, 1].imshow(

        cv2.cvtColor(
            position_image,
            cv2.COLOR_BGR2RGB
        )

    )

    axes[2, 1].set_title(
        "GPS vs Estimated Position"
    )


    for ax in axes.ravel():

        ax.axis("off")


    fig.suptitle(

        f"{frame_name}\n"

        f"GPS: {gps_latitude:.7f}, {gps_longitude:.7f} | "

        f"Estimate: {estimated_latitude:.7f}, "
        f"{estimated_longitude:.7f} | "

        f"Error: {localization_error:.3f} m",

        fontsize=15

    )


    plt.tight_layout()

    fig.savefig(

        dashboard_path,

        dpi=120,

        bbox_inches="tight"

    )


    if DISPLAY_VISUALIZATIONS:

        plt.show()

    else:

        plt.close(fig)


    print("\nVisualization files saved:")

    print("  Drone image:", drone_path)

    print("  Satellite ROI:", roi_path)

    print(
        "  Total matches:",
        frame_visual_dir / "03_total_matches.jpg"
    )

    print(
        "  Inlier matches:",
        frame_visual_dir / "04_inlier_matches.jpg"
    )

    print(
        "  Outlier matches:",
        frame_visual_dir / "05_outlier_matches.jpg"
    )

    print(
        "  Position:",
        frame_visual_dir / "06_position_visualization.jpg"
    )

    print("  Dashboard:", dashboard_path)


# ================================================================
# 16. INITIALIZE RESULT STORAGE
# ================================================================

result_rows = []

timing_rows = []

experiment_start = time.perf_counter()


# ================================================================
# 17. OPEN SATELLITE MAP
# ================================================================

print("\nOpening satellite GeoTIFF...")

map_src = rasterio.open(MAP_PATH)

print("Map CRS:", map_src.crs)

print(
    "Map dimensions:",
    map_src.width,
    "x",
    map_src.height
)

print("Map opened successfully.")

# The complete 20 GB map is NOT loaded into RAM.
# Rasterio reads only the metadata needed for coordinate conversion.


# ================================================================
# 18. MULTIPLE-FRAME PROCESSING
# ================================================================

for frame_index, frame_path in enumerate(
    frame_files,
    start=1
):

    frame_start = time.perf_counter()

    frame_name = frame_path.name

    print("\n" + "=" * 65)

    print(
        f"FRAME {frame_index}/{TOTAL_FRAMES}: {frame_name}"
    )

    print("=" * 65)


    # ------------------------------------------------------------
    # INITIALIZE FRAME RESULTS
    # ------------------------------------------------------------

    result = {

        "Frame_Name": frame_name,

        "ROI_Name": "",

        "Status": "FAILED",

        "GPS_Latitude": np.nan,

        "GPS_Longitude": np.nan,

        "Estimated_Latitude": np.nan,

        "Estimated_Longitude": np.nan,

        "Relative_Altitude_m": np.nan,

        "Frame_Timestamp_sec": np.nan,

        "Roll_deg": np.nan,

        "Tilt_Displacement_East_m": np.nan,

        "Tilt_Displacement_North_m": np.nan,

        "Corrected_Latitude": np.nan,

        "Corrected_Longitude": np.nan,

        "Original_Error_m": np.nan,

        "Corrected_Error_m": np.nan,

        "Error_Improvement_m": np.nan,

        "Tilt_Correction_Status": "NOT_PROCESSED",

        "Total_Matches": 0,

        "Inliers": 0,

        "Outliers": 0,

        "Inlier_Percentage": np.nan,

        "East_Error_m": np.nan,

        "North_Error_m": np.nan,

        "Localization_Error_m": np.nan,

        "Error_Message": ""

    }


    timing = {

        "Frame_Name": frame_name,

        "Image_Load_sec": 0.0,

        "ROI_Load_sec": 0.0,

        "RANSAC_sec": 0.0,

        "Position_Estimation_sec": 0.0,

        "Error_Calculation_sec": 0.0,

        "Visualization_sec": 0.0,

        "Total_Frame_Processing_sec": 0.0

    }


    try:

        # --------------------------------------------------------
        # A. FIND CORRESPONDING ROI
        # --------------------------------------------------------

        if frame_name not in roi_lookup:

            raise ValueError(
                "Frame not found in ROI extraction summary."
            )


        roi_info = roi_lookup[frame_name]


        if roi_info["status"] != "SUCCESS":

            raise ValueError(
                "ROI extraction failed: "
                + str(roi_info["error"])
            )


        roi_path_value = roi_info["satellite_roi_path"]


        if (
            pd.isna(roi_path_value)
            or not str(roi_path_value).strip()
        ):

            roi_path = ROI_DIR / (
                Path(frame_name).stem + ".png"
            )

        else:

            roi_path = Path(str(roi_path_value))

            if not roi_path.is_absolute():

                roi_path = BASE_DIR / roi_path


        if not roi_path.exists():

            raise FileNotFoundError(
                f"ROI image not found: {roi_path}"
            )


        result["ROI_Name"] = roi_path.name


        # --------------------------------------------------------
        # B. GET GPS AND ALTITUDE
        # --------------------------------------------------------

        gps_lat = float(roi_info["latitude"])

        gps_lon = float(roi_info["longitude"])


        gps_sync_difference = float(
            roi_info["gps_sync_difference_sec"]
        )


        altitude = float(
            roi_info["relative_altitude_m"]
        )


        altitude_sync_difference = float(
            roi_info["altitude_sync_difference_sec"]
        )


        if (
            not np.isfinite(gps_lat)
            or not np.isfinite(gps_lon)
        ):

            raise ValueError("Invalid GPS coordinates.")


        if abs(gps_sync_difference) > GPS_SYNC_TOLERANCE:

            raise ValueError(
                "GPS synchronization exceeds tolerance."
            )


        if abs(altitude_sync_difference) > GPS_SYNC_TOLERANCE:

            raise ValueError(
                "Altitude synchronization exceeds tolerance."
            )


        result["GPS_Latitude"] = gps_lat

        result["GPS_Longitude"] = gps_lon

        result["Relative_Altitude_m"] = altitude

        # --------------------------------------------------------
        # B2. SYNCHRONIZE IMU ORIENTATION WITH THIS FRAME
        # --------------------------------------------------------

        frame_time_sec = frame_time_lookup.get(frame_name, np.nan)
        result["Frame_Timestamp_sec"] = frame_time_sec

        imu_orientation = None
        try:
            imu_orientation = get_nearest_imu_orientation(frame_time_sec)
            result["Roll_deg"] = imu_orientation["roll_deg"]
            result["IMU_Timestamp_sec"] = imu_orientation["imu_timestamp_sec"]
            result["IMU_sync_difference_sec"] = (
                imu_orientation["imu_sync_difference_sec"]
            )
            result["IMU_Sync_Status"] = "SUCCESS"
        except Exception as imu_error:
            result["IMU_Sync_Status"] = "FAILED: " + str(imu_error)
            print("IMU synchronization warning:", imu_error)

        # --------------------------------------------------------
        # C. LOAD DRONE IMAGE AND ROI IMAGE
        # --------------------------------------------------------

        image_load_start = time.perf_counter()


        drone_image = cv2.imread(

            str(frame_path),

            cv2.IMREAD_COLOR

        )


        if drone_image is None:

            raise ValueError("Unable to read drone image.")


        drone_height, drone_width = drone_image.shape[:2]


        timing["Image_Load_sec"] = (

            time.perf_counter() - image_load_start

        )


        roi_load_start = time.perf_counter()


        satellite_image = cv2.imread(

            str(roi_path),

            cv2.IMREAD_COLOR

        )


        if satellite_image is None:

            raise ValueError("Unable to read satellite ROI.")


        roi_height, roi_width = satellite_image.shape[:2]


        timing["ROI_Load_sec"] = (

            time.perf_counter() - roi_load_start

        )


        print(
            "Drone image:",
            drone_width,
            "x",
            drone_height
        )


        print(
            "Satellite ROI:",
            roi_width,
            "x",
            roi_height
        )


        # --------------------------------------------------------
        # D. ROMA MATCHING / INFERENCE
        # --------------------------------------------------------

        print("Running RoMa matching...")


        synchronize_device()

        roma_start = time.perf_counter()


        warp, certainty = roma_model.match(

            str(frame_path),

            str(roi_path)

        )


        synchronize_device()


        timing["RoMa_Matching_Inference_sec"] = (

            time.perf_counter() - roma_start

        )


        print(

            "RoMa matching completed:",

            round(
                timing["RoMa_Matching_Inference_sec"],
                4
            ),

            "seconds"

        )


        # --------------------------------------------------------
        # E. SAMPLE AND CONVERT MATCH COORDINATES
        # --------------------------------------------------------

        sampling_start = time.perf_counter()


        sampled_matches, sampled_certainty = roma_model.sample(

            warp,

            certainty,

            num=NUM_MATCHES

        )


        drone_points, satellite_points = (

            roma_model.to_pixel_coordinates(

                sampled_matches,

                drone_height,

                drone_width,

                roi_height,

                roi_width

            )

        )


        drone_points = to_numpy(
            drone_points
        ).reshape(-1, 2)


        satellite_points = to_numpy(
            satellite_points
        ).reshape(-1, 2)


        matches = np.concatenate(

            [
                drone_points,
                satellite_points
            ],

            axis=1

        )


        # --------------------------------------------------------
        # REMOVE INVALID MATCHES
        # --------------------------------------------------------

        valid_mask = np.isfinite(matches).all(axis=1)

        matches = matches[valid_mask]


        valid_mask = (

            (matches[:, 0] >= 0)

            & (matches[:, 0] < drone_width)

            & (matches[:, 1] >= 0)

            & (matches[:, 1] < drone_height)

            & (matches[:, 2] >= 0)

            & (matches[:, 2] < roi_width)

            & (matches[:, 3] >= 0)

            & (matches[:, 3] < roi_height)

        )


        matches = matches[valid_mask]


        total_matches = len(matches)


        result["Total_Matches"] = total_matches


        timing["Match_Sampling_Conversion_sec"] = (

            time.perf_counter() - sampling_start

        )


        print("Total valid matches:", total_matches)


        print(
            "Drone points shape:",
            drone_points.shape
        )


        print(
            "Satellite points shape:",
            satellite_points.shape
        )


        print(
            "Combined matches shape:",
            matches.shape
        )


        if total_matches < 4:

            raise ValueError(
                "Insufficient valid matches for homography."
            )


        # --------------------------------------------------------
        # F. RANSAC HOMOGRAPHY
        # --------------------------------------------------------

        print("Calculating RANSAC inliers and outliers...")


        ransac_start = time.perf_counter()



        drone_points = matches[:, :2].astype(
            np.float32
        )


        satellite_points = matches[:, 2:].astype(
            np.float32
        )


        homography, mask = cv2.findHomography(

            drone_points,

            satellite_points,

            cv2.RANSAC,

            RANSAC_THRESHOLD,

            maxIters=RANSAC_ITERATIONS,

            confidence=RANSAC_CONFIDENCE

        )


        timing["RANSAC_sec"] = (

            time.perf_counter() - ransac_start

        )


        if homography is None or mask is None:

            raise ValueError(
                "RANSAC homography estimation failed."
            )


        inlier_mask = mask.ravel().astype(bool)


        inliers = int(
            np.count_nonzero(inlier_mask)
        )


        outliers = int(
            total_matches - inliers
        )


        result["Inliers"] = inliers

        result["Outliers"] = outliers


        result["Inlier_Percentage"] = (

            inliers / total_matches * 100.0

        )


        print("Total matches:", total_matches)

        print("Inliers:", inliers)

        print("Outliers:", outliers)

        print(

            "Inlier percentage:",

            round(result["Inlier_Percentage"], 2),

            "%"

        )


        # --------------------------------------------------------
        # G. ESTIMATE DRONE POSITION IN SATELLITE ROI
        # --------------------------------------------------------

        print("Estimating drone position...")


        position_start = time.perf_counter()


        # Center of drone image.

        drone_center = np.array(

            [[

                [

                    (drone_width - 1) / 2.0,

                    (drone_height - 1) / 2.0

                ]

            ]],

            dtype=np.float32

        )


        # Project drone center into satellite ROI.

        estimated_roi_position = cv2.perspectiveTransform(

            drone_center,

            homography

        )


        estimated_roi_x = float(

            estimated_roi_position[0, 0, 0]

        )


        estimated_roi_y = float(

            estimated_roi_position[0, 0, 1]

        )


        if not (

            0 <= estimated_roi_x < roi_width

            and

            0 <= estimated_roi_y < roi_height

        ):

            raise ValueError(
                "Estimated position falls outside satellite ROI."
            )


        # --------------------------------------------------------
        # H. ROI PIXEL TO ORIGINAL MAP PIXEL
        # --------------------------------------------------------

        gps_row = float(roi_info["gps_row"])

        gps_col = float(roi_info["gps_col"])


        # ROI was extracted around the GPS map pixel.

        roi_row_start = (

            gps_row - (roi_height - 1) / 2.0

        )


        roi_col_start = (

            gps_col - (roi_width - 1) / 2.0

        )


        map_row = roi_row_start + estimated_roi_y

        map_col = roi_col_start + estimated_roi_x


        if not (

            0 <= map_row < map_src.height

            and

            0 <= map_col < map_src.width

        ):

            raise ValueError(
                "Estimated map pixel is outside GeoTIFF bounds."
            )


        # --------------------------------------------------------
        # I. MAP PIXEL TO LATITUDE / LONGITUDE
        # --------------------------------------------------------

        estimated_lon, estimated_lat = map_src.xy(

            map_row,

            map_col

        )


        # Convert if the map is not already EPSG:4326.

        if map_src.crg.to_epsg() != 4326:

            from rasterio.warp import transform


            transformed_x, transformed_y = transform(

                map_src.crg,

                "EPSG:4326",

                [estimated_lon],

                [estimated_lat]

            )


            estimated_lon = transformed_x[0]

            estimated_lat = transformed_y[0]


        estimated_lat = float(estimated_lat)

        estimated_lon = float(estimated_lon)


        result["Estimated_Latitude"] = estimated_lat

        result["Estimated_Longitude"] = estimated_lon


        timing["Position_Estimation_sec"] = (

            time.perf_counter() - position_start

        )


        print("Estimated latitude:", estimated_lat)

        print("Estimated longitude:", estimated_lon)


        # --------------------------------------------------------
        # J. CALCULATE LOCALIZATION ERROR
        # --------------------------------------------------------

        error_start = time.perf_counter()


        east_error, north_error, horizontal_error = (

            calculate_localization_error(

                gps_lat,

                gps_lon,

                estimated_lat,

                estimated_lon

            )

        )


        result["East_Error_m"] = east_error

        result["North_Error_m"] = north_error

        result["Localization_Error_m"] = horizontal_error

        result["Original_Error_m"] = horizontal_error


        ERROR_THRESHOLD = 9.0

        corrected_lat = np.nan
        corrected_lan = np.nan
        corrected_roi_x = None
        corrected_roi_y = None
        corrected_error = np.nan

        if horizontal_error > ERROR_THRESHOLD:

            print(
               f"Original error {horizontal_error:.3f} m > "
               f"{ERROR_THRESHOLD} m. Applying tilt correction..."
            )

            if imu_orientation is not None:
               try:
                   tilt_east_m, tilt_north_m = calculate_tilt_displacement_enu(
                      altitude,
                      imu_orientation["roll_deg"],
                      imu_orientation["pitch_deg"],
                      imu_orientation["yaw_deg"]
                   )

                   # Calculate corrected position
                   corrected_lat, corrected_lon = offset_latlon_by_enu(
                      estimated_lat,
                      estimated_lon,
                      -tilt_east_m,
                      -tilt_north_m
                   )

                   # Calculate corrected error
                   _, _, corrected_error = calculate_localization_error(
                      gps_lat, gps_lon, corrected_lat, corrected_lon
                   )

                   result["Tilt_Displacement_East_m"] = tilt_east_m
                   result["Tilt_Displacement_North_m"] = tilt_north_m
                   result["Corrected_Latitude"] = corrected_lat
                   result["Corrected_Longitude"] = corrected_lon
                   result["Corrected_Error_m"] = corrected_error
                   result["Error_Improvement_m"] = (
                       horizontal_error - corrected_error
                   )

                   result["Tilt_Correction_Status"] = "SUCCESS"

                   # Convert corrected WGS84 coordinate back to map CRS and ROI
                   corrected_map_x = corrected_lon
                   corrected_map_y = corrected_lat

                   if map_src.crs.to_epsg() != 4326:
                       from rasterio.warp import transform

                       corrected_x_values, corrected_y_values = transform(
                           "EPSG:4326", map_src.crs,
                           [corrected_lon], [corrected_lat]
                       )

                       corrected_map_x = corrected_x_values[0]
                       corrected_map_y = corrected_y_values[0]
   
                   corrected_map_row, corrected_map_col = map_src.index(
                       corrected_map_x, corrected_map_y
                   )
  
                   corrected_roi_x = corrected_map_col - roi_col_start
                   corrected_roi_y = corrected_map_row - roi_row_start

                   print(
                       "Tilt displacement (E, N):",
                       f"{tilt_east_m:.3f}, {tilt_north_m:.3f} m"
                   )

                   print(
                        "Corrected position:",
                        f"{corrected_lat:.8f}, {corrected_lon:.8f}"
                   )

                   print(
                        "Original / corrected error:",
                        f"{horizontal_error:.3f} / {corrected_error:.3f} m"
                   )

               except Exception as correction_error:
                   result["Tilt_Correction_Status"] = (
                       "FAILED: " + str(correction_error)
                   )
                   print("Tilt correction warning:", correction_error)

               else:
                   result["Tilt_Correction_Status"] = (
                     "SKIPPED: IMU orientation unavailable"
                 )

        else:

            # Original error is 9 metres or less.
            # Keep original RoMa position without tilt correction.

            corrected_lat = estimated_lat
            corrected_lon = estimated_lon
            corrected_error = horizontal_error
  
            result["Corrected_Latitude"] = corrected_lat
            result["Corrected_Longitude"] = corrected_lon
            result["Corrected_Error_m"] = corrected_error
            result["Error_Improvement_m"] = 0.0

            result["Tilt_Correction_Status"] = (
               "SKIPPED: Original error <= 9 m"
            )

            print(
               f"Original error {horizontal_error:.3f} m <= "
               f"{ERROR_THRESHOLD} m. Tilt correction skipped."
            )


        result["Status"] = "SUCCESS"


        print("\nGenerating frame visualizations...")


        visualization_start = time.perf_counter()


        save_frame_visualizations(

            frame_name,

            drone_image,

            satellite_image,

            drone_points,

            satellite_points,

            inlier_mask,

            gps_lat,

            gps_lon,

            estimated_lat,

            estimated_lon,

            estimated_roi_x,

            estimated_roi_y,

            horizontal_error,

            corrected_roi_x=corrected_roi_x,

            corrected_roi_y=corrected_roi_y,

            corrected_latitude=corrected_lat,

            corrected_longitude=corrected_lon,

            corrected_error=corrected_error

        )


        timing["Visualization_sec"] = (

            time.perf_counter() - visualization_start

        )


        print(
            "Visualization time:",
            round(timing["Visualization_sec"], 4),
            "seconds"
        )


    except Exception as error:

        result["Status"] = "FAILED"

        result["Error_Message"] = str(error)

        print("\nFRAME FAILED:", error)


    finally:

        # --------------------------------------------------------
        # M. TOTAL FRAME PROCESSING TIME
        # --------------------------------------------------------

        timing["Total_Frame_Processing_sec"] = (

            time.perf_counter() - frame_start

        )


        result_rows.append(result)

        timing_rows.append(timing)


    print(

        "Total frame processing:",

        round(

            timing["Total_Frame_Processing_sec"],

            4

        ),

        "seconds"

    )


    # ------------------------------------------------------------
    # N. SAVE CHECKPOINTS
    # ------------------------------------------------------------

    if frame_index % CHECKPOINT_EVERY == 0:

        pd.DataFrame(result_rows).to_csv(

            RESULT_CSV,

            index=False

        )


        pd.DataFrame(timing_rows).to_csv(

            TIMING_CSV,

            index=False

        )


        print("\nCheckpoint saved at frame:", frame_index)


# ================================================================
# 19. CLOSE MAP
# ================================================================

map_src.close()


# ================================================================
# 20. SAVE FINAL RESULT CSV
# ================================================================

results_df = pd.DataFrame(result_rows)

timings_df = pd.DataFrame(timing_rows)


results_df.to_csv(

    RESULT_CSV,

    index=False

)


timings_df.to_csv(

    TIMING_CSV,

    index=False

)


# ================================================================
# 21. OVERALL PERFORMANCE SUMMARY
# ================================================================

experiment_end = time.perf_counter()


TOTAL_EXPERIMENT_TIME = (

    experiment_end - experiment_start

)


successful_df = results_df[

    results_df["Status"] == "SUCCESS"

]


failed_df = results_df[

    results_df["Status"] == "FAILED"

]


successful_timings = timings_df.loc[

    successful_df.index

]


summary = []


def add_summary(name, value):

    summary.append({

        "Metric": name,

        "Value": value

    })


# ------------------------------------------------
# FRAME STATISTICS
# ------------------------------------------------

add_summary(

    "Total_Frames",

    len(results_df)

)


add_summary(

    "Successfully_Processed_Frames",

    len(successful_df)

)


add_summary(

    "Failed_Frames",

    len(failed_df)

)


# ------------------------------------------------
# MODEL PERFORMANCE
# ------------------------------------------------

add_summary(

    "Model_Initialization_sec",

    MODEL_INITIALIZATION_TIME

)


if len(successful_timings) > 0:

    add_summary(

        "Total_RoMa_Matching_Inference_sec",

        successful_timings[
            "RoMa_Matching_Inference_sec"
        ].sum()

    )


    add_summary(

        "Average_RoMa_Inference_per_Frame_sec",

        successful_timings[
            "RoMa_Matching_Inference_sec"
        ].mean()

    )


    add_summary(

        "Minimum_RoMa_Inference_sec",

        successful_timings[
            "RoMa_Matching_Inference_sec"
        ].min()

    )


    add_summary(

        "Maximum_RoMa_Inference_sec",

        successful_timings[
            "RoMa_Matching_Inference_sec"
        ].max()

    )


    # ------------------------------------------------
    # PROCESSING TIMES
    # ------------------------------------------------

    time_columns = [

        "Image_Load_sec",

        "ROI_Load_sec",

        "RoMa_Matching_Inference_sec",

        "Match_Sampling_Conversion_sec",

        "RANSAC_sec",

        "Position_Estimation_sec",

        "Error_Calculation_sec",

        "Visualization_sec",

        "Total_Frame_Processing_sec"

    ]


    for column in time_columns:

        add_summary(

            "Total_" + column,

            successful_timings[column].sum()

        )


        add_summary(

            "Average_" + column,

            successful_timings[column].mean()

        )


    add_summary(

        "Fastest_Frame_Processing_sec",

        successful_timings[
            "Total_Frame_Processing_sec"
        ].min()

    )


    add_summary(

        "Slowest_Frame_Processing_sec",

        successful_timings[
            "Total_Frame_Processing_sec"
        ].max()

    )


    # ------------------------------------------------
    # MATCH STATISTICS
    # ------------------------------------------------

    add_summary(

        "Total_Matches_All_Frames",

        successful_df["Total_Matches"].sum()

    )


    add_summary(

        "Total_Inliers_All_Frames",

        successful_df["Inliers"].sum()

    )


    add_summary(

        "Total_Outliers_All_Frames",

        successful_df["Outliers"].sum()

    )


    add_summary(

        "Average_Inlier_Percentage",

        successful_df["Inlier_Percentage"].mean()

    )


    # ------------------------------------------------
    # LOCALIZATION PERFORMANCE
    # ------------------------------------------------

    add_summary(

        "Average_Localization_Error_m",

        successful_df["Localization_Error_m"].mean()

    )

    corrected_valid_df = successful_df[
        pd.to_numeric(
            successful_df["Corrected_Error_m"], errors="coerce"
        ).notna()
    ]

    add_summary(
        "Frames_With_Successful_Tilt_Correction",
        len(corrected_valid_df)
    )

    if len(corrected_valid_df) > 0:
        add_summary(
            "Average_Original_Error_On_Corrected_Frames_m",
            corrected_valid_df["Original_Error_m"].mean()
        )
        add_summary(
            "Average_Corrected_Error_m",
            corrected_valid_df["Corrected_Error_m"].mean()
        )
        add_summary(
            "Average_Error_Improvement_m",
            corrected_valid_df["Error_Improvement_m"].mean()
        )
        add_summary(
            "Frames_Improved_After_Correction",
            int((corrected_valid_df["Error_Improvement_m"] > 0).sum())
        )
        add_summary(
            "Frames_Worsened_After_Correction",
            int((corrected_valid_df["Error_Improvement_m"] < 0).sum())
        )

    add_summary(

        "Minimum_Localization_Error_m",

        successful_df["Localization_Error_m"].min()

    )


    add_summary(

        "Maximum_Localization_Error_m",

        successful_df["Localization_Error_m"].max()

    )


    add_summary(

        "Median_Localization_Error_m",

        successful_df["Localization_Error_m"].median()

    )


# ------------------------------------------------
# OVERALL EXPERIMENT TIME
# ------------------------------------------------

add_summary(

    "Total_Experiment_Wall_Time_sec",

    TOTAL_EXPERIMENT_TIME

)


add_summary(

    "ROI_Extraction_Time",

    "Not included - existing ROI images were used"

)


add_summary(

    "Visualization_Output_Directory",

    str(VISUALIZATION_DIR)

)


summary_df = pd.DataFrame(summary)


summary_df.to_csv(

    SUMMARY_CSV,

    index=False

)


# ================================================================
# 22. FINAL REPORT
# ================================================================

print("\n")

print("=" * 75)

print("ROMA MULTIPLE-FRAME EXPERIMENT COMPLETED")

print("=" * 75)


print("\nTOTAL FRAMES:", len(results_df))

print("SUCCESS:", len(successful_df))

print("FAILED:", len(failed_df))


print(

    "\nMODEL INITIALIZATION:",

    round(MODEL_INITIALIZATION_TIME, 3),

    "seconds"

)


print(

    "\nTOTAL EXPERIMENT TIME:",

    round(TOTAL_EXPERIMENT_TIME, 3),

    "seconds"

)


if len(successful_df) > 0:

    print(

        "\nAVERAGE ROMA INFERENCE:",

        round(

            successful_timings[
                "RoMa_Matching_Inference_sec"
            ].mean(),

            3

        ),

        "seconds/frame"

    )


    print(

        "\nAVERAGE FRAME PROCESSING:",

        round(

            successful_timings[
                "Total_Frame_Processing_sec"
            ].mean(),

            3

        ),

        "seconds/frame"

    )


    print(

        "\nAVERAGE LOCALIZATION ERROR:",

        round(

            successful_df[
                "Localization_Error_m"
            ].mean(),

            3

        ),

        "meters"

    )


    print(

        "\nAVERAGE VISUALIZATION TIME:",

        round(

            successful_timings[
                "Visualization_sec"
            ].mean(),

            3

        ),

        "seconds/frame"

    )


print("\nOUTPUT FILES")

print("-" * 75)

print("Localization results:", RESULT_CSV)

print("Processing times:", TIMING_CSV)

print("Overall performance:", SUMMARY_CSV)

print("Visualizations:", VISUALIZATION_DIR)


print("\n" + "=" * 75)

if len(failed_df) == 0:

    print("EXPERIMENT FINISHED SUCCESSFULLY")

else:

    print("EXPERIMENT FINISHED WITH SOME FAILED FRAMES")

print("=" * 75)


# ================================================================
# 23. DISPLAY FINAL TABLES IN JUPYTER
# ================================================================

display(results_df)

display(timings_df)

display(summary_df)
# ================================================================

experiment_end = time.perf_counter()


TOTAL_EXPERIMENT_TIME = (

    experiment_end - experiment_start

)


successful_df = results_df[

    results_df["Status"] == "SUCCESS"

]


failed_df = results_df[

    results_df["Status"] == "FAILED"

]


successful_timings = timings_df.loc[

    successful_df.index

]


summary = []


def add_summary(name, value):

    summary.append({

        "Metric": name,

        "Value": value

    })


# ------------------------------------------------
# FRAME STATISTICS
# ------------------------------------------------

add_summary(

    "Total_Frames",

    len(results_df)

)


add_summary(

    "Successfully_Processed_Frames",

    len(successful_df)

)


add_summary(

    "Failed_Frames",

    len(failed_df)

)


# ------------------------------------------------
# MODEL PERFORMANCE
# ------------------------------------------------

add_summary(

    "Model_Initialization_sec",

    MODEL_INITIALIZATION_TIME

)


if len(successful_timings) > 0:

    add_summary(

        "Total_RoMa_Matching_Inference_sec",

        successful_timings[
            "RoMa_Matching_Inference_sec"
        ].sum()

    )


    add_summary(

        "Average_RoMa_Inference_per_Frame_sec",

        successful_timings[
            "RoMa_Matching_Inference_sec"
        ].mean()

    )


    add_summary(

        "Minimum_RoMa_Inference_sec",

        successful_timings[
            "RoMa_Matching_Inference_sec"
        ].min()

    )


    add_summary(

        "Maximum_RoMa_Inference_sec",

        successful_timings[
            "RoMa_Matching_Inference_sec"
        ].max()

    )


    # ------------------------------------------------
    # PROCESSING TIMES
    # ------------------------------------------------

    time_columns = [

        "Image_Load_sec",

        "ROI_Load_sec",

        "RoMa_Matching_Inference_sec",

        "Match_Sampling_Conversion_sec",

        "RANSAC_sec",

        "Position_Estimation_sec",

        "Error_Calculation_sec",

        "Visualization_sec",

        "Total_Frame_Processing_sec"

    ]


    for column in time_columns:

        add_summary(

            "Total_" + column,

            successful_timings[column].sum()

        )


        add_summary(

            "Average_" + column,

            successful_timings[column].mean()

        )


    add_summary(

        "Fastest_Frame_Processing_sec",

        successful_timings[
            "Total_Frame_Processing_sec"
        ].min()

    )


    add_summary(

        "Slowest_Frame_Processing_sec",

        successful_timings[
            "Total_Frame_Processing_sec"
        ].max()

    )


    # ------------------------------------------------
    # MATCH STATISTICS
    # ------------------------------------------------

    add_summary(

        "Total_Matches_All_Frames",

        successful_df["Total_Matches"].sum()

    )


    add_summary(

        "Total_Inliers_All_Frames",

        successful_df["Inliers"].sum()

    )


    add_summary(

        "Total_Outliers_All_Frames",

        successful_df["Outliers"].sum()

    )


    add_summary(

        "Average_Inlier_Percentage",

        successful_df["Inlier_Percentage"].mean()

    )


    # ------------------------------------------------
    # LOCALIZATION PERFORMANCE
    # ------------------------------------------------

    add_summary(

        "Average_Localization_Error_m",

        successful_df["Localization_Error_m"].mean()

    )

    corrected_valid_df = successful_df[
        pd.to_numeric(
            successful_df["Corrected_Error_m"], errors="coerce"
        ).notna()
    ]

    add_summary(
        "Frames_With_Successful_Tilt_Correction",
        len(corrected_valid_df)
    )

    if len(corrected_valid_df) > 0:
        add_summary(
            "Average_Original_Error_On_Corrected_Frames_m",
            corrected_valid_df["Original_Error_m"].mean()
        )
        add_summary(
            "Average_Corrected_Error_m",
            corrected_valid_df["Corrected_Error_m"].mean()
        )
        add_summary(
            "Average_Error_Improvement_m",
            corrected_valid_df["Error_Improvement_m"].mean()
        )
        add_summary(
            "Frames_Improved_After_Correction",
            int((corrected_valid_df["Error_Improvement_m"] > 0).sum())
        )
        add_summary(
            "Frames_Worsened_After_Correction",
            int((corrected_valid_df["Error_Improvement_m"] < 0).sum())
        )

    add_summary(

        "Minimum_Localization_Error_m",

        successful_df["Localization_Error_m"].min()

    )


    add_summary(

        "Maximum_Localization_Error_m",

        successful_df["Localization_Error_m"].max()

    )


    add_summary(

        "Median_Localization_Error_m",

        successful_df["Localization_Error_m"].median()

    )


# ------------------------------------------------
# OVERALL EXPERIMENT TIME
# ------------------------------------------------

add_summary(

    "Total_Experiment_Wall_Time_sec",

    TOTAL_EXPERIMENT_TIME

)


add_summary(

    "ROI_Extraction_Time",

    "Not included - existing ROI images were used"

)


add_summary(

    "Visualization_Output_Directory",

    str(VISUALIZATION_DIR)

)


summary_df = pd.DataFrame(summary)


summary_df.to_csv(

    SUMMARY_CSV,

    index=False

)


# ================================================================
# 22. FINAL REPORT
# ================================================================

print("\n")

print("=" * 75)

print("ROMA MULTIPLE-FRAME EXPERIMENT COMPLETED")

print("=" * 75)


print("\nTOTAL FRAMES:", len(results_df))

print("SUCCESS:", len(successful_df))

print("FAILED:", len(failed_df))


print(

    "\nMODEL INITIALIZATION:",

    round(MODEL_INITIALIZATION_TIME, 3),

    "seconds"

)


print(

    "\nTOTAL EXPERIMENT TIME:",

    round(TOTAL_EXPERIMENT_TIME, 3),

    "seconds"

)


if len(successful_df) > 0:

    print(

        "\nAVERAGE ROMA INFERENCE:",

        round(

            successful_timings[
                "RoMa_Matching_Inference_sec"
            ].mean(),

            3

        ),

        "seconds/frame"

    )


    print(

        "\nAVERAGE FRAME PROCESSING:",

        round(

            successful_timings[
                "Total_Frame_Processing_sec"
            ].mean(),

            3

        ),

        "seconds/frame"

    )


    print(

        "\nAVERAGE LOCALIZATION ERROR:",

        round(

            successful_df[
                "Localization_Error_m"
            ].mean(),

            3

        ),

        "meters"

    )


    print(

        "\nAVERAGE VISUALIZATION TIME:",

        round(

            successful_timings[
                "Visualization_sec"
            ].mean(),

            3

        ),

        "seconds/frame"

    )


print("\nOUTPUT FILES")

print("-" * 75)

print("Localization results:", RESULT_CSV)

print("Processing times:", TIMING_CSV)

print("Overall performance:", SUMMARY_CSV)

print("Visualizations:", VISUALIZATION_DIR)


print("\n" + "=" * 75)

if len(failed_df) == 0:

    print("EXPERIMENT FINISHED SUCCESSFULLY")

else:

    print("EXPERIMENT FINISHED WITH SOME FAILED FRAMES")

print("=" * 75)


# ================================================================
# 23. DISPLAY FINAL TABLES IN JUPYTER
# ================================================================

display(results_df)

display(timings_df)

display(summary_df)
