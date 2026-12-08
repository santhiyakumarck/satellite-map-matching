
# ================================================================
# TINYROMA MULTIPLE-FRAME SATELLITE MAP MATCHING (SMM)
# Standalone TinyRoMa pipeline - NO IMU / NO TILT CORRECTION
# ================================================================

import os
import gc
import time
import math
import warnings
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
import rasterio

from rasterio.windows import from_bounds, Window
from rasterio.transform import xy, rowcol
from rasterio.enums import Resampling
from affine import Affine

import matplotlib.pyplot as plt
from IPython.display import display, clear_output
from romatch import tiny_roma_v1_outdoor

warnings.filterwarnings("ignore")

# ================================================================
# 1. CONFIGURATION
# ================================================================

BASE_DIR = Path(
    "/home/sandiya/raw_data/extracted_20261105"
)

FRAMES_DIR = BASE_DIR / "selected_frames_data"
MAP_PATH = BASE_DIR / "19gb_map" / "r2_map_tiff.tif"

FRAME_CSV = BASE_DIR / "frame_timestamps.csv"
GPS_CSV = BASE_DIR / "gps.csv"
ALTITUDE_CSV = BASE_DIR / "relative_altitude.csv"

OUTPUT_DIR = BASE_DIR / "TinyRoMa_Results"

ROI_DIR = OUTPUT_DIR / "satellite_rois"
MATCH_DIR = OUTPUT_DIR / "matching_images"
INLIER_OUTLIER_DIR = OUTPUT_DIR / "inlier_outlier_images"
POSITION_DIR = OUTPUT_DIR / "position_visualizations"
DASHBOARD_DIR = OUTPUT_DIR / "complete_visualizations"
RESULTS_DIR = OUTPUT_DIR / "results"
LOG_DIR = OUTPUT_DIR / "logs"

for folder in [
    OUTPUT_DIR,
    ROI_DIR,
    MATCH_DIR,
    INLIER_OUTLIER_DIR,
    POSITION_DIR,
    DASHBOARD_DIR,
    RESULTS_DIR,
    LOG_DIR
]:
    folder.mkdir(parents=True, exist_ok=True)


# ---------------- Camera / ROI settings ----------------

HFOV_DEG = 90.0
IMAGE_WIDTH = 1280
IMAGE_HEIGHT = 720

ROI_FACTOR = 1.5
MAX_ROI_DIMENSION = 1600

# Relative altitude is used for ROI ground footprint.
# This is not GPS altitude and is not used for any correction.

# ---------------- Matching settings ----------------

NUM_MATCHES = 5000

RANSAC_THRESHOLD = 5.0
RANSAC_MAX_ITERS = 10000
RANSAC_CONFIDENCE = 0.999

# ---------------- Synchronization ----------------

SYNC_TOLERANCE = 0.5

# None = process every available synchronized frame.
MAX_FRAMES = 1

# True: replace the previous frame display as the next frame arrives.
# False: retain every frame's output in the notebook (uses more memory).
CLEAR_PREVIOUS_OUTPUT = False

# ---------------- Device ----------------

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# ================================================================
# 2. DEVICE INFORMATION
# ================================================================

print("=" * 75)
print("TINYROMA MULTIPLE-FRAME SATELLITE MAP MATCHING")
print("=" * 75)

print("Device:", DEVICE)

if DEVICE == "cuda":
    print("GPU:", torch.cuda.get_device_name(0))
    print(
        "GPU memory:",
        round(torch.cuda.get_device_properties(0).total_memory / 1024**3, 2),
        "GB"
    )

print("Frames directory:", FRAMES_DIR)
print("Satellite map:", MAP_PATH)
print("Frame timestamp CSV:", FRAME_CSV)
print("GPS CSV:", GPS_CSV)
print("Relative altitude CSV:", ALTITUDE_CSV)
print("Output directory:", OUTPUT_DIR)
print("Requested matches:", NUM_MATCHES)
print("Synchronization tolerance:", SYNC_TOLERANCE, "seconds")

print("=" * 75)


# ================================================================
# 3. VERIFY INPUT PATHS
# ================================================================

required_paths = [
    FRAMES_DIR,
    MAP_PATH,
    FRAME_CSV,
    GPS_CSV,
    ALTITUDE_CSV
]

for path in required_paths:
    if not path.exists():
        raise FileNotFoundError(f"Missing input: {path}")

print("\nAll input paths verified!")


# ================================================================
# 4. HELPER FUNCTIONS FOR CSV COLUMN DETECTION
# ================================================================

def find_column(df, candidates, description):
    """
    Find the first matching column name from a list of candidates.
    Matching is case-insensitive.
    """

    lookup = {str(c).lower(): c for c in df.columns}

    for candidate in candidates:
        if candidate.lower() in lookup:
            return lookup[candidate.lower()]

    raise KeyError(
        f"Could not find {description}.\n"
        f"Expected one of: {candidates}\n"
        f"Available columns: {list(df.columns)}"
    )


def make_timestamp(df, sec_candidates, nsec_candidates,
                   ns_candidates, description):

    """
    Create timestamps in seconds.

    Supports either:
      - seconds + nanoseconds
      - timestamp_ns
    """

    lookup = {str(c).lower(): c for c in df.columns}

    for candidate in ns_candidates:
        if candidate.lower() in lookup:
            col = lookup[candidate.lower()]
            return pd.to_numeric(df[col], errors="coerce") / 1e9

    sec_col = None
    nsec_col = None

    for candidate in sec_candidates:
        if candidate.lower() in lookup:
            sec_col = lookup[candidate.lower()]
            break

    for candidate in nsec_candidates:
        if candidate.lower() in lookup:
            nsec_col = lookup[candidate.lower()]
            break

    if sec_col is None or nsec_col is None:
        raise KeyError(
            f"Cannot construct {description} timestamp.\n"
            f"Available columns: {list(df.columns)}"
        )

    sec = pd.to_numeric(df[sec_col], errors="coerce")
    nsec = pd.to_numeric(df[nsec_col], errors="coerce")

    return sec + nsec / 1e9


# ================================================================
# 5. READ AND SYNCHRONIZE CSV DATA
# ================================================================

print("\nReading CSV files...")

frame_df = pd.read_csv(FRAME_CSV)
gps_df = pd.read_csv(GPS_CSV)
alt_df = pd.read_csv(ALTITUDE_CSV)

print("Frame timestamp rows:", len(frame_df))
print("GPS rows:", len(gps_df))
print("Relative altitude rows:", len(alt_df))

# ---------------- Frame timestamps ----------------

frame_name_col = find_column(
    frame_df,
    ["frame_filename", "filename", "image_name", "frame_name"],
    "frame filename"
)

frame_df["frame_filename"] = frame_df[frame_name_col].astype(str)

frame_df["frame_timestamp"] = make_timestamp(
    frame_df,
    sec_candidates=[
        "frame_timestamp_sec",
        "timestamp_sec",
        "sec"
    ],
    nsec_candidates=[
        "header_timestamp_nanosec",
        "timestamp_nanosec",
        "nanosec",
        "nsec"
    ],
    ns_candidates=[
        "timestamp_ns",
        "frame_timestamp_ns"
    ],
    description="frame"
)

frame_df = frame_df[
    ["frame_filename", "frame_timestamp"]
].dropna()

# ---------------- GPS timestamps ----------------

gps_lat_col = find_column(
    gps_df,
    ["latitude", "lat"],
    "GPS latitude"
)

gps_lon_col = find_column(
    gps_df,
    ["longitude", "lon", "lng"],
    "GPS longitude"
)

gps_df["gps_timestamp"] = make_timestamp(
    gps_df,
    sec_candidates=[
        "gps_timestamp_sec",
        "timestamp_sec",
        "sec"
    ],
    nsec_candidates=[
        "gps_timestamp_nanosec",
        "timestamp_nanosec",
        "nanosec",
        "nsec"
    ],
    ns_candidates=[
        "timestamp_ns",
        "gps_timestamp_ns"
    ],
    description="GPS"
)

gps_df["gps_latitude"] = pd.to_numeric(
    gps_df[gps_lat_col], errors="coerce"
)

gps_df["gps_longitude"] = pd.to_numeric(
    gps_df[gps_lon_col], errors="coerce"
)

gps_df = gps_df[
    ["gps_timestamp", "gps_latitude", "gps_longitude"]
].dropna()

# ---------------- Relative altitude timestamps ----------------

alt_time_col = find_column(
    alt_df,
    ["timestamp_ns", "altitude_timestamp_ns", "timestamp"],
    "relative altitude timestamp"
)

altitude_col = find_column(
    alt_df,
    ["relative_altitude", "altitude", "rel_altitude", "rel_alt"],
    "relative altitude"
)

if "timestamp_ns" in str(alt_time_col).lower():
    alt_df["alt_timestamp"] = (
        pd.to_numeric(alt_df[alt_time_col], errors="coerce") / 1e9
    )
else:
    # Supports timestamp seconds if the CSV uses a seconds column.
    alt_df["alt_timestamp"] = pd.to_numeric(
        alt_df[alt_time_col], errors="coerce"
    )

alt_df["relative_altitude"] = pd.to_numeric(
    alt_df[altitude_col], errors="coerce"
)

alt_df = alt_df[
    ["alt_timestamp", "relative_altitude"]
].dropna()

# Sort before merge_asof
frame_df = frame_df.sort_values("frame_timestamp")
gps_df = gps_df.sort_values("gps_timestamp")
alt_df = alt_df.sort_values("alt_timestamp")

print("\nSynchronizing frame, GPS and relative altitude data...")

# Synchronize frames with nearest GPS timestamp.
synced = pd.merge_asof(
    frame_df,
    gps_df,
    left_on="frame_timestamp",
    right_on="gps_timestamp",
    direction="nearest",
    tolerance=SYNC_TOLERANCE
)

# Synchronize the result with nearest relative-altitude timestamp.
synced = pd.merge_asof(
    synced.sort_values("frame_timestamp"),
    alt_df,
    left_on="frame_timestamp",
    right_on="alt_timestamp",
    direction="nearest",
    tolerance=SYNC_TOLERANCE
)

synced = synced.dropna(
    subset=[
        "gps_latitude",
        "gps_longitude",
        "relative_altitude"
    ]
).copy()

# Keep only frames that actually exist.
synced["frame_path"] = synced["frame_filename"].apply(
    lambda name: FRAMES_DIR / name
)

synced = synced[
    synced["frame_path"].apply(lambda p: p.exists())
].reset_index(drop=True)

if MAX_FRAMES is not None:
    synced = synced.head(MAX_FRAMES).copy()

print("\nSynchronization completed.")
print("Available synchronized frames:", len(synced))

if len(synced) == 0:
    raise RuntimeError(
        "No synchronized frames found. Check the CSV column names, "
        "timestamps, filenames and synchronization tolerance."
    )

# Save synchronized metadata for reference.
synced.to_csv(
    RESULTS_DIR / "synchronized_frame_metadata.csv",
    index=False
)


# ================================================================
# 6. OPEN SATELLITE GEOTIFF
# ================================================================

print("\nOpening satellite GeoTIFF...")

map_dataset = rasterio.open(MAP_PATH)

print("Map CRS:", map_dataset.crs)
print("Map dimensions:", map_dataset.width, "x", map_dataset.height)
print("Map bounds:", map_dataset.bounds)

if map_dataset.crs is None:
    raise RuntimeError("Satellite GeoTIFF has no CRS.")

if map_dataset.crs.to_epsg() != 4326:
    raise RuntimeError(
        "This script expects an EPSG:4326 satellite GeoTIFF. "
        "Reproject the map or adapt the coordinate conversion."
    )

print("Satellite map opened successfully!")


# ================================================================
# 7. ROI EXTRACTION FUNCTIONS
# ================================================================

def calculate_vfov(hfov_deg, image_width, image_height):

    hfov_rad = math.radians(hfov_deg)

    vfov_rad = 2.0 * math.atan(
        math.tan(hfov_rad / 2.0) *
        image_height / image_width
    )

    return math.degrees(vfov_rad)


def convert_to_uint8(image):

    """
    Convert satellite raster data to uint8 for matching and display.
    """

    if image.dtype == np.uint8:
        return image

    output = np.zeros(image.shape, dtype=np.uint8)

    for channel in range(image.shape[2]):

        band = image[:, :, channel].astype(np.float32)

        low = np.nanpercentile(band, 2)
        high = np.nanpercentile(band, 98)

        if high <= low:
            output[:, :, channel] = 0
            continue

        band = (band - low) / (high - low)
        band = np.clip(band, 0, 1) * 255

        output[:, :, channel] = band.astype(np.uint8)

    return output


def extract_satellite_roi(
    latitude,
    longitude,
    relative_altitude,
    frame_width,
    frame_height
):

    """
    Extract a satellite ROI around the GPS position.

    Ground footprint is calculated from relative altitude and camera FOV.
    ROI is enlarged using ROI_FACTOR and resized to MAX_ROI_DIMENSION.

    Returns:
        roi_rgb
        roi_transform
        roi_information
    """

    altitude = float(relative_altitude)

    if not np.isfinite(altitude) or altitude <= 0:
        raise ValueError(
            f"Invalid relative altitude: {relative_altitude}"
        )

    hfov_rad = math.radians(HFOV_DEG)

    vfov_deg = calculate_vfov(
        HFOV_DEG,
        frame_width,
        frame_height
    )

    vfov_rad = math.radians(vfov_deg)

    # Ground footprint in metres.
    ground_width = (
        2.0 * altitude * math.tan(hfov_rad / 2.0)
    )

    ground_height = (
        2.0 * altitude * math.tan(vfov_rad / 2.0)
    )

    roi_width_m = ground_width * ROI_FACTOR
    roi_height_m = ground_height * ROI_FACTOR

    # Approximate conversion from metres to degrees.
    metres_per_degree_lat = 111320.0

    metres_per_degree_lon = (
        111320.0 * math.cos(math.radians(latitude))
    )

    half_lat = (
        roi_height_m / 2.0
    ) / metres_per_degree_lat

    half_lon = (
        roi_width_m / 2.0
    ) / metres_per_degree_lon

    left = longitude - half_lon
    right = longitude + half_lon
    bottom = latitude - half_lat
    top = latitude + half_lat

    # Convert geographic bounds to raster window.
    raw_window = from_bounds(
        left,
        bottom,
        right,
        top,
        transform=map_dataset.transform
    )

    col_start = max(0, int(math.floor(raw_window.col_off)))
    row_start = max(0, int(math.floor(raw_window.row_off)))

    col_end = min(
        map_dataset.width,
        int(math.ceil(raw_window.col_off + raw_window.width))
    )

    row_end = min(
        map_dataset.height,
        int(math.ceil(raw_window.row_off + raw_window.height))
    )

    if col_end <= col_start or row_end <= row_start:
        raise ValueError(
            "Satellite ROI is outside the GeoTIFF boundary."
        )

    window = Window(
        col_start,
        row_start,
        col_end - col_start,
        row_end - row_start
    )

    original_height = int(window.height)
    original_width = int(window.width)

    # Resize while preserving aspect ratio.
    scale = min(
        1.0,
        MAX_ROI_DIMENSION / max(original_width, original_height)
    )

    resized_width = max(1, int(round(original_width * scale)))
    resized_height = max(1, int(round(original_height * scale)))

    # Read RGB channels.
    band_count = map_dataset.count

    if band_count >= 3:
        bands = [1, 2, 3]
    else:
        raise ValueError(
            "Satellite map must contain at least 3 image bands."
        )

    roi_data = map_dataset.read(
        indexes=bands,
        window=window,
        out_shape=(
            3,
            resized_height,
            resized_width
        ),
        resampling=Resampling.bilinear
    )

    roi_rgb = np.transpose(roi_data, (1, 2, 0))
    roi_rgb = convert_to_uint8(roi_rgb)

    # Correct transform for the resized ROI.
    roi_transform = rasterio.windows.transform(
        window,
        map_dataset.transform
    )

    roi_transform = (
        roi_transform *
        Affine.scale(
            original_width / resized_width,
            original_height / resized_height
        )
    )

    roi_information = {
        "roi_width": resized_width,
        "roi_height": resized_height,
        "ground_width_m": roi_width_m,
        "ground_height_m": roi_height_m,
        "vfov_deg": vfov_deg
    }

    return roi_rgb, roi_transform, roi_information


# ================================================================
# 8. LOAD TINYROMA MODEL
# ================================================================

print("\nLoading TinyRoMa Outdoor model...")

model_load_start = time.perf_counter()

if DEVICE == "cuda":
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()

tiny_roma_model = tiny_roma_v1_outdoor(
    device=DEVICE
)

tiny_roma_model.eval()

if DEVICE == "cuda":
    torch.cuda.synchronize()

model_load_time = time.perf_counter() - model_load_start

print("TinyRoMa model loaded successfully!")
print("Model initialization time:", round(model_load_time, 4), "seconds")


# ================================================================
# 9. GPU MEMORY INFORMATION
# ================================================================

def get_gpu_memory():

    if DEVICE != "cuda":
        return {
            "allocated_gb": 0.0,
            "reserved_gb": 0.0,
            "peak_allocated_gb": 0.0,
            "free_gb": 0.0
        }

    allocated = torch.cuda.memory_allocated(0) / 1024**3
    reserved = torch.cuda.memory_reserved(0) / 1024**3
    peak = torch.cuda.max_memory_allocated(0) / 1024**3

    free_bytes, total_bytes = torch.cuda.mem_get_info(0)
    free_gb = free_bytes / 1024**3

    return {
        "allocated_gb": allocated,
        "reserved_gb": reserved,
        "peak_allocated_gb": peak,
        "free_gb": free_gb
    }


# ================================================================
# 10. TINYROMA MATCHING
# ================================================================

def tinyroma_matching(
    drone_path,
    satellite_path,
    drone_shape,
    satellite_shape
):

    """
    Run TinyRoMa matching and convert normalized matches to pixels.

    TinyRoMa match() returns warp and certainty.
    sample() returns correspondence coordinates and confidence.
    """

    if DEVICE == "cuda":
        torch.cuda.synchronize()

    match_start = time.perf_counter()

    with torch.inference_mode():

        warp, certainty = tiny_roma_model.match(
            str(drone_path),
            str(satellite_path)
        )

        matches, confidence = tiny_roma_model.sample(
            warp,
            certainty,
            num=NUM_MATCHES
        )

        # TinyRoMa pixel conversion expects a PyTorch tensor.
        matches_tensor = torch.as_tensor(
            matches,
            dtype=torch.float32,
            device=DEVICE
        )

        drone_h, drone_w = drone_shape[:2]
        satellite_h, satellite_w = satellite_shape[:2]

        kpts1, kpts2 = tiny_roma_model.to_pixel_coordinates(
            matches_tensor,
            drone_h,
            drone_w,
            satellite_h,
            satellite_w
        )

    if DEVICE == "cuda":
        torch.cuda.synchronize()

    matching_time = time.perf_counter() - match_start

    # Convert outputs to NumPy.
    kpts1 = kpts1.detach().cpu().numpy()
    kpts2 = kpts2.detach().cpu().numpy()

    if torch.is_tensor(confidence):
        confidence_np = confidence.detach().cpu().numpy()
    else:
        confidence_np = np.asarray(confidence)

    # Keep only finite correspondences.
    valid = (
        np.isfinite(kpts1).all(axis=1) &
        np.isfinite(kpts2).all(axis=1) &
        np.isfinite(confidence_np.reshape(-1))
    )

    kpts1 = kpts1[valid].astype(np.float32)
    kpts2 = kpts2[valid].astype(np.float32)
    confidence_np = confidence_np.reshape(-1)[valid]

    return (
        kpts1,
        kpts2,
        confidence_np,
        matching_time
    )


# ================================================================
# 11. RANSAC AND POSITION ESTIMATION
# ================================================================

def run_ransac_and_estimate_position(
    drone_points,
    satellite_points,
    drone_shape,
    roi_transform
):

    """
    Estimate homography from drone pixels to satellite ROI pixels.

    Project the drone image centre through the homography.
    Convert the projected satellite pixel into latitude/longitude.
    """

    result = {
        "homography": None,
        "mask": None,
        "inliers": 0,
        "outliers": 0,
        "inlier_ratio": 0.0,
        "estimated_latitude": np.nan,
        "estimated_longitude": np.nan,
        "projected_x": np.nan,
        "projected_y": np.nan,
        "ransac_time": 0.0
    }

    if len(drone_points) < 4:
        return result

    ransac_start = time.perf_counter()

    H, mask = cv2.findHomography(
        drone_points,
        satellite_points,
        cv2.RANSAC,
        RANSAC_THRESHOLD,
        maxIters=RANSAC_MAX_ITERS,
        confidence=RANSAC_CONFIDENCE
    )

    result["ransac_time"] = (
        time.perf_counter() - ransac_start
    )

    if H is None or mask is None:
        return result

    mask = mask.ravel().astype(bool)

    inlier_count = int(np.sum(mask))
    outlier_count = int(len(mask) - inlier_count)

    result["homography"] = H
    result["mask"] = mask
    result["inliers"] = inlier_count
    result["outliers"] = outlier_count
    result["inlier_ratio"] = (
        inlier_count / len(mask) if len(mask) > 0 else 0.0
    )

    # Drone image centre.
    drone_h, drone_w = drone_shape[:2]

    center_point = np.array(
        [[
            [drone_w / 2.0, drone_h / 2.0]
        ]],
        dtype=np.float32
    )

    # Project image centre into satellite ROI.
    projected = cv2.perspectiveTransform(
        center_point,
        H
    )

    projected_x = float(projected[0, 0, 0])
    projected_y = float(projected[0, 0, 1])

    result["projected_x"] = projected_x
    result["projected_y"] = projected_y

    # Convert projected ROI pixel to geographic coordinates.
    estimated_lon, estimated_lat = xy(
        roi_transform,
        projected_y,
        projected_x,
        offset="center"
    )

    result["estimated_latitude"] = float(estimated_lat)
    result["estimated_longitude"] = float(estimated_lon)

    return result


# ================================================================
# 12. LOCALIZATION ERROR
# ================================================================

def haversine_distance(
    lat1,
    lon1,
    lat2,
    lon2
):

    """
    Calculate distance in metres between two geographic coordinates.
    """

    earth_radius = 6371000.0

    lat1 = math.radians(float(lat1))
    lon1 = math.radians(float(lon1))
    lat2 = math.radians(float(lat2))
    lon2 = math.radians(float(lon2))

    dlat = lat2 - lat1
    dlon = lon2 - lon1

    a = (
        math.sin(dlat / 2.0) ** 2 +
        math.cos(lat1) *
        math.cos(lat2) *
        math.sin(dlon / 2.0) ** 2
    )

    c = 2.0 * math.atan2(
        math.sqrt(a),
        math.sqrt(1.0 - a)
    )

    return earth_radius * c


# ================================================================
# 13. MATCH VISUALIZATION FUNCTIONS
# ================================================================

def create_match_visualization(
    drone_rgb,
    satellite_rgb,
    drone_points,
    satellite_points,
    selected_indices,
    max_display_matches=5000
):

    """
    Create OpenCV match visualization for selected correspondences.
    """

    if len(selected_indices) == 0:
        return np.zeros((400, 800, 3), dtype=np.uint8)

    if len(selected_indices) > max_display_matches:
        selected_indices = selected_indices[:max_display_matches]

    selected_drone = drone_points[selected_indices]
    selected_satellite = satellite_points[selected_indices]

    kp1 = [
        cv2.KeyPoint(
            float(p[0]),
            float(p[1]),
            3
        )
        for p in selected_drone
    ]

    kp2 = [
        cv2.KeyPoint(
            float(p[0]),
            float(p[1]),
            3
        )
        for p in selected_satellite
    ]

    dmatches = [
        cv2.DMatch(
            _queryIdx=i,
            _trainIdx=i,
            _distance=1.0
        )
        for i in range(len(kp1))
    ]

    # OpenCV expects BGR.
    drone_bgr = cv2.cvtColor(
        drone_rgb,
        cv2.COLOR_RGB2BGR
    )

    satellite_bgr = cv2.cvtColor(
        satellite_rgb,
        cv2.COLOR_RGB2BGR
    )

    match_image = cv2.drawMatches(
        drone_bgr,
        kp1,
        satellite_bgr,
        kp2,
        dmatches,
        None,
        flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS
    )

    return match_image


# ================================================================
# 14. POSITION VISUALIZATION
# ================================================================


def create_match_visualization(
    drone_rgb,
    satellite_rgb,
    drone_points,
    satellite_points,
    selected_indices,
    max_display_matches=5000,
    line_color=(0, 255, 0)
):

    """
    Create match visualization.

    line_color is in BGR format:
        Green = (0, 255, 0)
        Red   = (0, 0, 255)
    """

    if len(selected_indices) == 0:
        return np.zeros((400, 800, 3), dtype=np.uint8)

    if len(selected_indices) > max_display_matches:
        selected_indices = selected_indices[:max_display_matches]

    selected_drone = drone_points[selected_indices]
    selected_satellite = satellite_points[selected_indices]

    kp1 = [
        cv2.KeyPoint(float(p[0]), float(p[1]), 3)
        for p in selected_drone
    ]

    kp2 = [
        cv2.KeyPoint(float(p[0]), float(p[1]), 3)
        for p in selected_satellite
    ]

    dmatches = [
        cv2.DMatch(
            _queryIdx=i,
            _trainIdx=i,
            _distance=1.0
        )
        for i in range(len(kp1))
    ]

    drone_bgr = cv2.cvtColor(
        drone_rgb,
        cv2.COLOR_RGB2BGR
    )

    satellite_bgr = cv2.cvtColor(
        satellite_rgb,
        cv2.COLOR_RGB2BGR
    )

    match_image = cv2.drawMatches(
        drone_bgr,
        kp1,
        satellite_bgr,
        kp2,
        dmatches,
        None,
        matchColor=line_color,
        singlePointColor=line_color,
        flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS
    )

    return match_image



# ================================================================
# 15. SAVE AND DISPLAY FRAME DASHBOARD
# ================================================================

def create_frame_dashboard(
    frame_number,
    frame_name,
    drone_rgb,
    satellite_rgb,
    total_matches_image,
    inlier_image,
    outlier_image,
    position_image,
    metrics,
    save_path
):

    """
    Display and save a complete per-frame dashboard.
    """

    fig, axes = plt.subplots(
        3,
        3,
        figsize=(20, 15)
    )

    fig.suptitle(
        f"TinyRoMa SMM - Frame {frame_number}: {frame_name}",
        fontsize=17,
        fontweight="bold"
    )

    image_items = [
        (axes[0, 0], drone_rgb, "01. Drone Image"),
        (axes[0, 1], satellite_rgb, "02. Satellite ROI"),
        (axes[0, 2], position_image, "03. Position Visualization"),
        (
            axes[1, 0],
            cv2.cvtColor(total_matches_image, cv2.COLOR_BGR2RGB),
            "04. Total Matches"
        ),
        (
            axes[1, 1],
            cv2.cvtColor(inlier_image, cv2.COLOR_BGR2RGB),
            "05. RANSAC Inliers"
        ),
        (
            axes[1, 2],
            cv2.cvtColor(outlier_image, cv2.COLOR_BGR2RGB),
            "06. RANSAC Outliers"
        )
    ]

    for ax, image, title in image_items:
        ax.imshow(image)
        ax.set_title(title, fontsize=11)
        ax.axis("off")

    # Metrics panel.
    axes[2, 0].axis("off")
    axes[2, 1].axis("off")
    axes[2, 2].axis("off")

    metrics_text = (
        f"FRAME: {frame_number} / {metrics['total_frames']}\n"
        f"Filename: {frame_name}\n\n"
        f"Total matches: {metrics['total_matches']}\n"
        f"Inliers: {metrics['inliers']}\n"
        f"Outliers: {metrics['outliers']}\n"
        f"Inlier ratio: {metrics['inlier_ratio']:.2f}%\n\n"
        f"GPS latitude: {metrics['gps_latitude']:.8f}\n"
        f"GPS longitude: {metrics['gps_longitude']:.8f}\n"
        f"Estimated latitude: {metrics['estimated_latitude']:.8f}\n"
        f"Estimated longitude: {metrics['estimated_longitude']:.8f}\n"
        f"Localization error: {metrics['localization_error']:.3f} m\n\n"
        f"ROI extraction: {metrics['roi_time']:.4f} s\n"
        f"TinyRoMa matching: {metrics['matching_time']:.4f} s\n"
        f"RANSAC: {metrics['ransac_time']:.4f} s\n"
        f"Visualization: {metrics['visualization_time']:.4f} s\n"
        f"Total frame processing: {metrics['total_frame_time']:.4f} s\n\n"
        f"GPU allocated: {metrics['gpu_allocated']:.3f} GB\n"
        f"GPU reserved: {metrics['gpu_reserved']:.3f} GB\n"
        f"GPU peak allocated: {metrics['gpu_peak']:.3f} GB\n"
        f"GPU free: {metrics['gpu_free']:.3f} GB"
    )

    axes[2, 0].text(
        0.0,
        1.0,
        metrics_text,
        va="top",
        fontsize=10,
        family="monospace"
    )

    axes[2, 1].text(
        0.0,
        1.0,
        "TINYROMA LOCALIZATION\n\n"
        "Position is estimated by projecting\n"
        "the drone image centre through the\n"
        "RANSAC homography into the satellite ROI.\n\n"
        "Localization error is calculated against\n"
        "the synchronized GPS coordinate.",
        va="top",
        fontsize=11
    )

    axes[2, 2].text(
        0.0,
        1.0,
        "PIPELINE\n\n"
        "Drone frame\n"
        "     ↓\n"
        "Satellite ROI\n"
        "     ↓\n"
        "TinyRoMa matching\n"
        "     ↓\n"
        "RANSAC\n"
        "     ↓\n"
        "Position estimation\n"
        "     ↓\n"
        "GPS error calculation",
        va="top",
        fontsize=11
    )

    plt.tight_layout(rect=[0, 0, 1, 0.96])

    fig.savefig(
        save_path,
        dpi=130,
        bbox_inches="tight"
    )

    display(fig)
    plt.close(fig)


# ================================================================
# 16. MAIN BATCH PROCESSING LOOP
# ================================================================

results = []

overall_start = time.perf_counter()

total_frames = len(synced)

print("\n" + "=" * 75)
print("STARTING TINYROMA BATCH PROCESSING")
print("Total frames:", total_frames)
print("=" * 75)


for frame_number, row in enumerate(
    synced.itertuples(index=False),
    start=1
):

    frame_start = time.perf_counter()

    frame_name = row.frame_filename
    frame_path = Path(row.frame_path)

    gps_latitude = float(row.gps_latitude)
    gps_longitude = float(row.gps_longitude)
    relative_altitude = float(row.relative_altitude)

    frame_output_dir = DASHBOARD_DIR / Path(frame_name).stem
    frame_output_dir.mkdir(parents=True, exist_ok=True)

    print("\n" + "=" * 75)
    print(
        f"FRAME {frame_number}/{total_frames}: {frame_name}"
    )
    print("=" * 75)

    try:

        # --------------------------------------------------------
        # A. LOAD DRONE IMAGE
        # --------------------------------------------------------

        drone_bgr = cv2.imread(str(frame_path))

        if drone_bgr is None:
            raise ValueError(
                f"Unable to read drone image: {frame_path}"
            )

        drone_rgb = cv2.cvtColor(
            drone_bgr,
            cv2.COLOR_BGR2RGB
        )

        drone_height, drone_width = drone_rgb.shape[:2]

        print(
            "Drone image:",
            drone_width,
            "x",
            drone_height
        )

        # --------------------------------------------------------
        # B. EXTRACT SATELLITE ROI
        # --------------------------------------------------------

        roi_start = time.perf_counter()

        satellite_rgb, roi_transform, roi_info = (
            extract_satellite_roi(
                gps_latitude,
                gps_longitude,
                relative_altitude,
                drone_width,
                drone_height
            )
        )

        roi_time = time.perf_counter() - roi_start

        satellite_height, satellite_width = satellite_rgb.shape[:2]

        print(
            "Satellite ROI:",
            satellite_width,
            "x",
            satellite_height
        )

        # Save satellite ROI.
        satellite_roi_path = (
            ROI_DIR / f"{Path(frame_name).stem}_roi.jpg"
        )

        cv2.imwrite(
            str(satellite_roi_path),
            cv2.cvtColor(
                satellite_rgb,
                cv2.COLOR_RGB2BGR
            )
        )

        # TinyRoMa.match() accepts image paths.
        # Save the resized ROI as a temporary/per-frame image.
        tinyroma_roi_path = (
            frame_output_dir / "02_satellite_roi.jpg"
        )

        cv2.imwrite(
            str(tinyroma_roi_path),
            cv2.cvtColor(
                satellite_rgb,
                cv2.COLOR_RGB2BGR
            )
        )

        # --------------------------------------------------------
        # C. RUN TINYROMA MATCHING
        # --------------------------------------------------------

        print("\nRunning TinyRoMa matching...")

        if DEVICE == "cuda":
            torch.cuda.reset_peak_memory_stats()

        (
            drone_points,
            satellite_points,
            confidence,
            matching_time
        ) = tinyroma_matching(
            frame_path,
            tinyroma_roi_path,
            drone_rgb.shape,
            satellite_rgb.shape
        )

        total_matches = len(drone_points)

        print(
            "TinyRoMa matching completed:",
            round(matching_time, 4),
            "seconds"
        )

        print("Total valid matches:", total_matches)
        print("Drone points shape:", drone_points.shape)
        print("Satellite points shape:", satellite_points.shape)

        # --------------------------------------------------------
        # D. RANSAC
        # --------------------------------------------------------

        print("\nCalculating RANSAC inliers and outliers...")

        ransac_result = run_ransac_and_estimate_position(
            drone_points,
            satellite_points,
            drone_rgb.shape,
            roi_transform
        )

        inliers = ransac_result["inliers"]
        outliers = ransac_result["outliers"]
        inlier_ratio = ransac_result["inlier_ratio"] * 100.0

        print("Total matches:", total_matches)
        print("Inliers:", inliers)
        print("Outliers:", outliers)
        print("Inlier percentage:", round(inlier_ratio, 2), "%")

        estimated_latitude = ransac_result["estimated_latitude"]
        estimated_longitude = ransac_result["estimated_longitude"]

        # --------------------------------------------------------
        # E. LOCALIZATION ERROR
        # --------------------------------------------------------

        localization_error = np.nan

        if (
            np.isfinite(estimated_latitude) and
            np.isfinite(estimated_longitude)
        ):

            localization_error = haversine_distance(
                gps_latitude,
                gps_longitude,
                estimated_latitude,
                estimated_longitude
            )

            print("\nEstimated drone position:")
            print("Estimated latitude:", estimated_latitude)
            print("Estimated longitude:", estimated_longitude)

            print(
                "Localization error:",
                round(localization_error, 3),
                "m"
            )

        else:
            print(
                "\nPosition estimation failed for this frame."
            )

        # --------------------------------------------------------
        # F. GENERATE MATCH VISUALIZATIONS
        # --------------------------------------------------------

        print("\nGenerating frame visualizations...")

        visualization_start = time.perf_counter()

        all_indices = np.arange(total_matches)

        if ransac_result["mask"] is not None:
            inlier_indices = np.where(
                ransac_result["mask"]
            )[0]

            outlier_indices = np.where(
                ~ransac_result["mask"]
            )[0]
        else:
            inlier_indices = np.array([], dtype=int)
            outlier_indices = np.arange(total_matches)

        
        # ALL MATCHES - GREEN
        total_matches_image = create_match_visualization(
           drone_rgb,
             satellite_rgb,
             drone_points,
             satellite_points,
             all_indices,
             line_color=(0, 255, 0)
        )

        # RANSAC INLIERS - GREEN
        inlier_image = create_match_visualization(
             drone_rgb,
             satellite_rgb,
             drone_points,
             satellite_points,
             inlier_indices,
             line_color=(0, 255, 0)
        )

        # RANSAC OUTLIERS - RED
        outlier_image = create_match_visualization(
             drone_rgb,
             satellite_rgb,
             drone_points,
             satellite_points,
             outlier_indices,
             line_color=(0, 0, 255)
        )


        position_image = create_position_visualization(
            satellite_rgb,
            roi_transform,
            gps_latitude,
            gps_longitude,
            estimated_latitude,
            estimated_longitude
        )

        visualization_time = (
            time.perf_counter() - visualization_start
        )

        # --------------------------------------------------------
        # G. SAVE INDIVIDUAL VISUALIZATIONS
        # --------------------------------------------------------

        frame_stem = Path(frame_name).stem

        drone_save_path = (
            frame_output_dir / "01_drone_image.jpg"
        )

        roi_save_path = (
            frame_output_dir / "02_satellite_roi.jpg"
        )

        total_match_save_path = (
            frame_output_dir / "03_total_matches.jpg"
        )

        inlier_save_path = (
            frame_output_dir / "04_inlier_matches.jpg"
        )

        outlier_save_path = (
            frame_output_dir / "05_outlier_matches.jpg"
        )

        position_save_path = (
            frame_output_dir / "06_position_visualization.jpg"
        )

        dashboard_save_path = (
            frame_output_dir / "07_combined_dashboard.jpg"
        )

        cv2.imwrite(
            str(drone_save_path),
            cv2.cvtColor(drone_rgb, cv2.COLOR_RGB2BGR)
        )

        cv2.imwrite(
            str(roi_save_path),
            cv2.cvtColor(satellite_rgb, cv2.COLOR_RGB2BGR)
        )

        cv2.imwrite(
            str(total_match_save_path),
            total_matches_image
        )

        cv2.imwrite(
            str(inlier_save_path),
            inlier_image
        )

        cv2.imwrite(
            str(outlier_save_path),
            outlier_image
        )

        cv2.imwrite(
            str(position_save_path),
            cv2.cvtColor(
                position_image,
                cv2.COLOR_RGB2BGR
            )
        )

        # --------------------------------------------------------
        # H. TIMING AND GPU MEMORY
        # --------------------------------------------------------

        total_frame_time = (
            time.perf_counter() - frame_start
        )

        gpu_info = get_gpu_memory()

        # --------------------------------------------------------
        # I. BUILD METRICS
        # --------------------------------------------------------

        metrics = {
            "total_frames": total_frames,
            "total_matches": total_matches,
            "inliers": inliers,
            "outliers": outliers,
            "inlier_ratio": inlier_ratio,

            "gps_latitude": gps_latitude,
            "gps_longitude": gps_longitude,

            "estimated_latitude": estimated_latitude,
            "estimated_longitude": estimated_longitude,

            "localization_error": localization_error,

            "roi_time": roi_time,
            "matching_time": matching_time,
            "ransac_time": ransac_result["ransac_time"],
            "visualization_time": visualization_time,
            "total_frame_time": total_frame_time,

            "gpu_allocated": gpu_info["allocated_gb"],
            "gpu_reserved": gpu_info["reserved_gb"],
            "gpu_peak": gpu_info["peak_allocated_gb"],
            "gpu_free": gpu_info["free_gb"]
        }

        # --------------------------------------------------------
        # J. DISPLAY DASHBOARD IN JUPYTER
        # --------------------------------------------------------

        if CLEAR_PREVIOUS_OUTPUT:
            clear_output(wait=True)

        create_frame_dashboard(
            frame_number,
            frame_name,
            drone_rgb,
            satellite_rgb,
            total_matches_image,
            inlier_image,
            outlier_image,
            position_image,
            metrics,
            dashboard_save_path
        )

        # --------------------------------------------------------
        # K. PRINT FRAME SUMMARY
        # --------------------------------------------------------

        print("\nFrame processing summary:")
        print("Total matches:", total_matches)
        print("Inliers:", inliers)
        print("Outliers:", outliers)
        print("Inlier ratio:", round(inlier_ratio, 2), "%")
        print("ROI extraction time:", round(roi_time, 4), "s")
        print("TinyRoMa matching time:", round(matching_time, 4), "s")
        print(
            "RANSAC time:",
            round(ransac_result["ransac_time"], 4),
            "s"
        )
        print("Visualization time:", round(visualization_time, 4), "s")
        print(
            "Total frame processing:",
            round(total_frame_time, 4),
            "seconds"
        )

        print("\nGPU memory:")
        print("Allocated:", round(gpu_info["allocated_gb"], 3), "GB")
        print("Reserved:", round(gpu_info["reserved_gb"], 3), "GB")
        print("Peak:", round(gpu_info["peak_allocated_gb"], 3), "GB")
        print("Free:", round(gpu_info["free_gb"], 3), "GB")

        print("\nVisualization files saved:")
        print("Drone image:", drone_save_path)
        print("Satellite ROI:", roi_save_path)
        print("Total matches:", total_match_save_path)
        print("Inlier matches:", inlier_save_path)
        print("Outlier matches:", outlier_save_path)
        print("Position:", position_save_path)
        print("Dashboard:", dashboard_save_path)

        # --------------------------------------------------------
        # L. SAVE FRAME RESULT
        # --------------------------------------------------------

        result_row = {
            "Frame_Number": frame_number,
            "Frame_Filename": frame_name,
            "Frame_Timestamp": row.frame_timestamp,

            "GPS_Latitude": gps_latitude,
            "GPS_Longitude": gps_longitude,
            "Relative_Altitude": relative_altitude,

            "ROI_Width": satellite_width,
            "ROI_Height": satellite_height,

            "Total_Matches": total_matches,
            "Inliers": inliers,
            "Outliers": outliers,
            "Inlier_Percentage": inlier_ratio,

            "Estimated_Latitude": estimated_latitude,
            "Estimated_Longitude": estimated_longitude,
            "Localization_Error_m": localization_error,

            "ROI_Time_s": roi_time,
            "TinyRoMa_Matching_Time_s": matching_time,
            "RANSAC_Time_s": ransac_result["ransac_time"],
            "Visualization_Time_s": visualization_time,
            "Total_Frame_Time_s": total_frame_time,

            "GPU_Allocated_GB": gpu_info["allocated_gb"],
            "GPU_Reserved_GB": gpu_info["reserved_gb"],
            "GPU_Peak_GB": gpu_info["peak_allocated_gb"],
            "GPU_Free_GB": gpu_info["free_gb"],

            "Status": "SUCCESS"
        }

        results.append(result_row)

        # Save CSV after every successfully processed frame.
        results_df = pd.DataFrame(results)

        results_csv_path = (
            RESULTS_DIR / "tinyroma_localization_results.csv"
        )

        results_df.to_csv(
            results_csv_path,
            index=False
        )

        print("\nResults CSV updated:", results_csv_path)

        # --------------------------------------------------------
        # M. CLEANUP
        # --------------------------------------------------------

        del drone_bgr
        del drone_rgb
        del satellite_rgb
        del total_matches_image
        del inlier_image
        del outlier_image
        del position_image

        del drone_points
        del satellite_points
        del confidence

        if DEVICE == "cuda":
            torch.cuda.empty_cache()

        gc.collect()

    except Exception as error:

        print("\nFRAME PROCESSING ERROR:")
        print(frame_name)
        print(type(error).__name__, ":", error)

        results.append({
            "Frame_Number": frame_number,
            "Frame_Filename": frame_name,
            "Frame_Timestamp": row.frame_timestamp,
            "GPS_Latitude": gps_latitude,
            "GPS_Longitude": gps_longitude,
            "Relative_Altitude": relative_altitude,
            "Status": "FAILED",
            "Error": str(error)
        })

        # Save progress even when a frame fails.
        pd.DataFrame(results).to_csv(
            RESULTS_DIR / "tinyroma_localization_results.csv",
            index=False
        )

        if DEVICE == "cuda":
            torch.cuda.empty_cache()

        gc.collect()

        continue


# ================================================================
# 17. FINAL PERFORMANCE SUMMARY
# ================================================================

overall_total_time = (
    time.perf_counter() - overall_start
)

results_df = pd.DataFrame(results)

final_csv_path = (
    RESULTS_DIR / "tinyroma_localization_results.csv"
)

results_df.to_csv(
    final_csv_path,
    index=False
)

successful = results_df[
    results_df["Status"] == "SUCCESS"
].copy()

failed_count = len(results_df) - len(successful)

print("\n\n")
print("=" * 75)
print("TINYROMA BATCH PROCESSING COMPLETED")
print("=" * 75)

print("Total requested frames:", total_frames)
print("Processed frames:", len(results_df))
print("Successful frames:", len(successful))
print("Failed frames:", failed_count)

if len(successful) > 0:

    print("\nMATCHING PERFORMANCE")
    print(
        "Average total matches:",
        round(successful["Total_Matches"].mean(), 2)
    )

    print(
        "Average inliers:",
        round(successful["Inliers"].mean(), 2)
    )

    print(
        "Average outliers:",
        round(successful["Outliers"].mean(), 2)
    )

    print(
        "Average inlier percentage:",
        round(successful["Inlier_Percentage"].mean(), 2),
        "%"
    )

    print("\nLOCALIZATION PERFORMANCE")

    valid_errors = successful[
        "Localization_Error_m"
    ].dropna()

    if len(valid_errors) > 0:

        print(
            "Mean localization error:",
            round(valid_errors.mean(), 3),
            "m"
        )

        print(
            "Median localization error:",
            round(valid_errors.median(), 3),
            "m"
        )

        print(
            "Minimum localization error:",
            round(valid_errors.min(), 3),
            "m"
        )

        print(
            "Maximum localization error:",
            round(valid_errors.max(), 3),
            "m"
        )

        print(
            "Standard deviation:",
            round(valid_errors.std(), 3),
            "m"
        )

    print("\nPROCESSING TIME")

    print(
        "Average ROI extraction:",
        round(successful["ROI_Time_s"].mean(), 4),
        "s"
    )

    print(
        "Average TinyRoMa matching:",
        round(successful["TinyRoMa_Matching_Time_s"].mean(), 4),
        "s"
    )

    print(
        "Average RANSAC:",
        round(successful["RANSAC_Time_s"].mean(), 4),
        "s"
    )

    print(
        "Average visualization:",
        round(successful["Visualization_Time_s"].mean(), 4),
        "s"
    )

    print(
        "Average frame processing:",
        round(successful["Total_Frame_Time_s"].mean(), 4),
        "s"
    )

    print("\nGPU MEMORY")

    print(
        "Maximum peak allocated:",
        round(successful["GPU_Peak_GB"].max(), 3),
        "GB"
    )

print("\nMODEL INITIALIZATION TIME:")
print(round(model_load_time, 4), "seconds")

print("\nOVERALL BATCH TIME:")
print(round(overall_total_time, 3), "seconds")

print("\nRESULTS CSV:")
print(final_csv_path)

print("\nVISUALIZATION DIRECTORY:")
print(DASHBOARD_DIR)

print("=" * 75)


# ================================================================
# 18. SAVE FINAL PERFORMANCE SUMMARY
# ================================================================

summary = {
    "Total_Frames_Requested": total_frames,
    "Frames_Processed": len(results_df),
    "Successful_Frames": len(successful),
    "Failed_Frames": failed_count,
    "Model_Load_Time_s": model_load_time,
    "Overall_Batch_Time_s": overall_total_time
}

if len(successful) > 0:

    summary.update({
        "Average_Matches": successful["Total_Matches"].mean(),
        "Average_Inliers": successful["Inliers"].mean(),
        "Average_Outliers": successful["Outliers"].mean(),
        "Average_Inlier_Percentage": successful["Inlier_Percentage"].mean(),
        "Average_Localization_Error_m": successful["Localization_Error_m"].mean(),
        "Median_Localization_Error_m": successful["Localization_Error_m"].median(),
        "Average_TinyRoMa_Time_s": successful["TinyRoMa_Matching_Time_s"].mean(),
        "Average_Frame_Time_s": successful["Total_Frame_Time_s"].mean(),
        "Maximum_GPU_Peak_GB": successful["GPU_Peak_GB"].max()
    })

pd.DataFrame([summary]).to_csv(
    RESULTS_DIR / "tinyroma_performance_summary.csv",
    index=False
)

print(
    "\nFinal performance summary saved:",
    RESULTS_DIR / "tinyroma_performance_summary.csv"
)

map_dataset.close()

print("\nSatellite map closed.")
print("TinyRoMa batch pipeline finished.")
