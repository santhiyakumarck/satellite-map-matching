# ================================================================
# TINYROMA MULTIPLE-FRAME SATELLITE MAP MATCHING (SMM)
# Standalone TinyRoMa pipeline
# NO IMU / NO TILT CORRECTION
#
# Visualizations:
#   1. Drone image
#   2. Satellite ROI
#   3. Total matches       -> GREEN lines
#   4. RANSAC inliers      -> GREEN lines
#   5. RANSAC outliers     -> RED lines
#   6. Estimated position on satellite ROI
# ================================================================

import gc
import math
import time
import warnings
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
import rasterio
import matplotlib.pyplot as plt

from affine import Affine
from rasterio.windows import from_bounds, Window
from rasterio.transform import xy
from rasterio.enums import Resampling
from IPython.display import display, clear_output
from romatch import tiny_roma_v1_outdoor

warnings.filterwarnings("ignore")


# ================================================================
# 1. CONFIGURATION
# ================================================================

BASE_DIR = Path("/home/sandiya/raw_data/extracted_20261105")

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
    OUTPUT_DIR, ROI_DIR, MATCH_DIR, INLIER_OUTLIER_DIR,
    POSITION_DIR, DASHBOARD_DIR, RESULTS_DIR, LOG_DIR
]:
    folder.mkdir(parents=True, exist_ok=True)


# Camera and ROI settings
HFOV_DEG = 90.0
IMAGE_WIDTH = 1280
IMAGE_HEIGHT = 720
ROI_FACTOR = 1.5
MAX_ROI_DIMENSION = 1600

# Matching settings
NUM_MATCHES = 5000
RANSAC_THRESHOLD = 5.0
RANSAC_MAX_ITERS = 10000
RANSAC_CONFIDENCE = 0.999

# Timestamp synchronization
SYNC_TOLERANCE = 0.5

# None = process all synchronized frames.
# Keep 1 for a one-frame test; change to None for all frames.
MAX_FRAMES = 1

# True replaces previous Jupyter output as each frame is processed.
CLEAR_PREVIOUS_OUTPUT = False

# Maximum correspondences drawn in each match image.
# None means draw all matches.
MAX_DISPLAY_MATCHES = 5000

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


# ================================================================
# 2. DEVICE AND INPUT INFORMATION
# ================================================================

print("=" * 75)
print("TINYROMA MULTIPLE-FRAME SATELLITE MAP MATCHING")
print("=" * 75)
print("Device:", DEVICE)

if DEVICE == "cuda":
    print("GPU:", torch.cuda.get_device_name(0))
    print(
        "GPU total memory:",
        round(torch.cuda.get_device_properties(0).total_memory / 1024**3, 2),
        "GB"
    )

print("Frames:", FRAMES_DIR)
print("Satellite map:", MAP_PATH)
print("Frame timestamps:", FRAME_CSV)
print("GPS:", GPS_CSV)
print("Relative altitude:", ALTITUDE_CSV)
print("Output:", OUTPUT_DIR)
print("=" * 75)


# ================================================================
# 3. VERIFY INPUT PATHS
# ================================================================

required_paths = [
    FRAMES_DIR, MAP_PATH, FRAME_CSV, GPS_CSV, ALTITUDE_CSV
]

for path in required_paths:
    if not path.exists():
        raise FileNotFoundError(f"Missing input: {path}")

print("\nAll input paths verified.")


# ================================================================
# 4. TIMESTAMP AND CSV HELPERS
# ================================================================

def find_column(df, candidates, description):
    lookup = {str(c).strip().lower(): c for c in df.columns}

    for candidate in candidates:
        if candidate.lower() in lookup:
            return lookup[candidate.lower()]

    raise KeyError(
        f"Cannot find {description}. Expected one of {candidates}. "
        f"Available columns: {list(df.columns)}"
    )


def make_timestamp(
    df,
    sec_candidates,
    nsec_candidates,
    ns_candidates,
    description
):
    """Return timestamps in seconds from ns or sec+nsec columns."""

    lookup = {str(c).strip().lower(): c for c in df.columns}

    for candidate in ns_candidates:
        if candidate.lower() in lookup:
            col = lookup[candidate.lower()]
            return pd.to_numeric(df[col], errors="coerce") / 1e9

    sec_col = next(
        (lookup[c.lower()] for c in sec_candidates if c.lower() in lookup),
        None
    )
    nsec_col = next(
        (lookup[c.lower()] for c in nsec_candidates if c.lower() in lookup),
        None
    )

    if sec_col is None or nsec_col is None:
        raise KeyError(
            f"Cannot construct {description} timestamp. "
            f"Available columns: {list(df.columns)}"
        )

    sec = pd.to_numeric(df[sec_col], errors="coerce")
    nsec = pd.to_numeric(df[nsec_col], errors="coerce")
    return sec + nsec / 1e9


def make_altitude_timestamp(df, time_col):
    """Handle nanosecond timestamps and seconds timestamps."""

    name = str(time_col).strip().lower()
    values = pd.to_numeric(df[time_col], errors="coerce")

    if "ns" in name:
        return values / 1e9

    # Large epoch-like values are likely nanoseconds even if named timestamp.
    finite = values.dropna()
    if len(finite) and finite.abs().median() > 1e12:
        return values / 1e9

    return values


print("\nReading CSV files...")

frame_df = pd.read_csv(FRAME_CSV)
gps_df = pd.read_csv(GPS_CSV)
alt_df = pd.read_csv(ALTITUDE_CSV)

print("Frame timestamp rows:", len(frame_df))
print("GPS rows:", len(gps_df))
print("Relative altitude rows:", len(alt_df))


# Frame timestamp data
frame_name_col = find_column(
    frame_df,
    ["frame_filename", "filename", "image_name", "frame_name"],
    "frame filename"
)

frame_df["frame_filename"] = frame_df[frame_name_col].astype(str)

frame_df["frame_timestamp"] = make_timestamp(
    frame_df,
    sec_candidates=["frame_timestamp_sec", "timestamp_sec", "sec"],
    nsec_candidates=[
        "header_timestamp_nanosec", "timestamp_nanosec", "nanosec", "nsec"
    ],
    ns_candidates=["timestamp_ns", "frame_timestamp_ns"],
    description="frame"
)

frame_df = frame_df[
    ["frame_filename", "frame_timestamp"]
].dropna()


# GPS data
gps_lat_col = find_column(gps_df, ["latitude", "lat"], "GPS latitude")
gps_lon_col = find_column(
    gps_df, ["longitude", "lon", "lng"], "GPS longitude"
)

gps_df["gps_timestamp"] = make_timestamp(
    gps_df,
    sec_candidates=["gps_timestamp_sec", "timestamp_sec", "sec"],
    nsec_candidates=[
        "gps_timestamp_nanosec", "timestamp_nanosec", "nanosec", "nsec"
    ],
    ns_candidates=["timestamp_ns", "gps_timestamp_ns"],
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


# Relative altitude data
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

alt_df["alt_timestamp"] = make_altitude_timestamp(
    alt_df, alt_time_col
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

print("\nSynchronizing frame, GPS and relative altitude...")

synced = pd.merge_asof(
    frame_df,
    gps_df,
    left_on="frame_timestamp",
    right_on="gps_timestamp",
    direction="nearest",
    tolerance=SYNC_TOLERANCE
)

synced = pd.merge_asof(
    synced.sort_values("frame_timestamp"),
    alt_df,
    left_on="frame_timestamp",
    right_on="alt_timestamp",
    direction="nearest",
    tolerance=SYNC_TOLERANCE
)

synced = synced.dropna(
    subset=["gps_latitude", "gps_longitude", "relative_altitude"]
).copy()

synced["frame_path"] = synced["frame_filename"].apply(
    lambda name: FRAMES_DIR / name
)

synced = synced[
    synced["frame_path"].apply(lambda path: path.exists())
].reset_index(drop=True)

if MAX_FRAMES is not None:
    synced = synced.head(MAX_FRAMES).copy()

if len(synced) == 0:
    raise RuntimeError(
        "No synchronized frames found. Check filenames, CSV timestamp "
        "columns, timestamp units and SYNC_TOLERANCE."
    )

synced.to_csv(
    RESULTS_DIR / "synchronized_frame_metadata.csv",
    index=False
)

print("Synchronized frames available:", len(synced))


# ================================================================
# 5. OPEN SATELLITE GEOTIFF
# ================================================================

print("\nOpening satellite GeoTIFF...")

map_dataset = rasterio.open(MAP_PATH)

print("Map CRS:", map_dataset.crs)
print("Map dimensions:", map_dataset.width, "x", map_dataset.height)
print("Map bounds:", map_dataset.bounds)

if map_dataset.crs is None or map_dataset.crs.to_epsg() != 4326:
    map_dataset.close()
    raise RuntimeError(
        "This script expects an EPSG:4326 GeoTIFF. "
        "Reproject the map or adapt the coordinate conversion."
    )

if map_dataset.count < 3:
    map_dataset.close()
    raise RuntimeError("Satellite map must contain at least 3 bands.")

print("Satellite map opened successfully.")


# ================================================================
# 6. ROI EXTRACTION
# ================================================================

def calculate_vfov(hfov_deg, image_width, image_height):
    hfov_rad = math.radians(hfov_deg)
    vfov_rad = 2.0 * math.atan(
        math.tan(hfov_rad / 2.0) * image_height / image_width
    )
    return math.degrees(vfov_rad)


def convert_to_uint8(image):
    if image.dtype == np.uint8:
        return image

    output = np.zeros(image.shape, dtype=np.uint8)

    for channel in range(image.shape[2]):
        band = image[:, :, channel].astype(np.float32)
        finite = band[np.isfinite(band)]

        if finite.size == 0:
            continue

        low, high = np.percentile(finite, [2, 98])

        if high <= low:
            continue

        band = (band - low) / (high - low)
        band = np.clip(band, 0, 1) * 255
        band[~np.isfinite(band)] = 0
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
    Extract ROI around GPS coordinate.

    Relative altitude is used only to calculate the camera ground footprint.
    GPS latitude/longitude are used as the ROI centre and ground truth.
    No IMU or tilt correction is used.
    """

    altitude = float(relative_altitude)

    if not np.isfinite(altitude) or altitude <= 0:
        raise ValueError(f"Invalid relative altitude: {relative_altitude}")

    vfov_deg = calculate_vfov(
        HFOV_DEG, frame_width, frame_height
    )

    ground_width_m = (
        2.0 * altitude * math.tan(math.radians(HFOV_DEG / 2.0))
    )
    ground_height_m = (
        2.0 * altitude * math.tan(math.radians(vfov_deg / 2.0))
    )

    roi_width_m = ground_width_m * ROI_FACTOR
    roi_height_m = ground_height_m * ROI_FACTOR

    metres_per_degree_lat = 111320.0
    metres_per_degree_lon = (
        111320.0 * math.cos(math.radians(latitude))
    )

    if abs(metres_per_degree_lon) < 1e-6:
        raise ValueError("Invalid longitude scale at this latitude.")

    half_lat = (roi_height_m / 2.0) / metres_per_degree_lat
    half_lon = (roi_width_m / 2.0) / metres_per_degree_lon

    left = longitude - half_lon
    right = longitude + half_lon
    bottom = latitude - half_lat
    top = latitude + half_lat

    raw_window = from_bounds(
        left, bottom, right, top,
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
        raise ValueError("Satellite ROI is outside the GeoTIFF boundary.")

    window = Window(
        col_start,
        row_start,
        col_end - col_start,
        row_end - row_start
    )

    original_width = int(window.width)
    original_height = int(window.height)

    scale = min(
        1.0,
        MAX_ROI_DIMENSION / max(original_width, original_height)
    )

    resized_width = max(1, int(round(original_width * scale)))
    resized_height = max(1, int(round(original_height * scale)))

    roi_data = map_dataset.read(
        indexes=[1, 2, 3],
        window=window,
        out_shape=(3, resized_height, resized_width),
        resampling=Resampling.bilinear
    )

    roi_rgb = np.transpose(roi_data, (1, 2, 0))
    roi_rgb = convert_to_uint8(roi_rgb)

    roi_transform = rasterio.windows.transform(
        window, map_dataset.transform
    )

    roi_transform = (
        roi_transform *
        Affine.scale(
            original_width / resized_width,
            original_height / resized_height
        )
    )

    roi_info = {
        "roi_width": resized_width,
        "roi_height": resized_height,
        "ground_width_m": roi_width_m,
        "ground_height_m": roi_height_m,
        "vfov_deg": vfov_deg
    }

    return roi_rgb, roi_transform, roi_info


# ================================================================
# 7. LOAD TINYROMA MODEL
# ================================================================

print("\nLoading TinyRoMa Outdoor model...")

model_load_start = time.perf_counter()

if DEVICE == "cuda":
    torch.cuda.empty_cache()

tiny_roma_model = tiny_roma_v1_outdoor(device=DEVICE)
tiny_roma_model.eval()

if DEVICE == "cuda":
    torch.cuda.synchronize()

model_load_time = time.perf_counter() - model_load_start

print("TinyRoMa loaded successfully.")
print("Model initialization time:", round(model_load_time, 4), "seconds")


# ================================================================
# 8. GPU MEMORY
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
    free_bytes, _ = torch.cuda.mem_get_info(0)

    return {
        "allocated_gb": allocated,
        "reserved_gb": reserved,
        "peak_allocated_gb": peak,
        "free_gb": free_bytes / 1024**3
    }


# ================================================================
# 9. TINYROMA MATCHING
# ================================================================

def tinyroma_matching(
    drone_path,
    satellite_path,
    drone_shape,
    satellite_shape
):
    """
    Run TinyRoMa matching.

    IMPORTANT:
    - Do not pass device= to model.match().
    - to_pixel_coordinates() expects a torch Tensor.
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

    kpts1 = kpts1.detach().cpu().numpy()
    kpts2 = kpts2.detach().cpu().numpy()

    if torch.is_tensor(confidence):
        confidence_np = confidence.detach().cpu().numpy()
    else:
        confidence_np = np.asarray(confidence)

    confidence_np = confidence_np.reshape(-1)

    valid = (
        np.isfinite(kpts1).all(axis=1) &
        np.isfinite(kpts2).all(axis=1) &
        np.isfinite(confidence_np)
    )

    kpts1 = kpts1[valid].astype(np.float32)
    kpts2 = kpts2[valid].astype(np.float32)
    confidence_np = confidence_np[valid]

    return kpts1, kpts2, confidence_np, matching_time


# ================================================================
# 10. RANSAC AND POSITION ESTIMATION
# ================================================================

def run_ransac_and_estimate_position(
    drone_points,
    satellite_points,
    drone_shape,
    roi_transform
):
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

    result["ransac_time"] = time.perf_counter() - ransac_start

    if H is None or mask is None:
        return result

    mask = mask.ravel().astype(bool)

    inlier_count = int(mask.sum())
    outlier_count = int(len(mask) - inlier_count)

    result["homography"] = H
    result["mask"] = mask
    result["inliers"] = inlier_count
    result["outliers"] = outlier_count
    result["inlier_ratio"] = (
        inlier_count / len(mask) if len(mask) else 0.0
    )

    drone_h, drone_w = drone_shape[:2]

    centre = np.array(
        [[[drone_w / 2.0, drone_h / 2.0]]],
        dtype=np.float32
    )

    projected = cv2.perspectiveTransform(centre, H)

    projected_x = float(projected[0, 0, 0])
    projected_y = float(projected[0, 0, 1])

    result["projected_x"] = projected_x
    result["projected_y"] = projected_y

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
# 11. LOCALIZATION ERROR
# ================================================================

def haversine_distance(lat1, lon1, lat2, lon2):
    earth_radius = 6371000.0

    lat1, lon1, lat2, lon2 = map(
        math.radians,
        [float(lat1), float(lon1), float(lat2), float(lon2)]
    )

    dlat = lat2 - lat1
    dlon = lon2 - lon1

    a = (
        math.sin(dlat / 2.0) ** 2 +
        math.cos(lat1) * math.cos(lat2) *
        math.sin(dlon / 2.0) ** 2
    )

    return earth_radius * 2.0 * math.atan2(
        math.sqrt(a), math.sqrt(1.0 - a)
    )


# ================================================================
# 12. MATCH VISUALIZATION
# ================================================================

def create_match_visualization(
    drone_rgb,
    satellite_rgb,
    drone_points,
    satellite_points,
    selected_indices,
    line_color=(0, 255, 0),
    max_display_matches=MAX_DISPLAY_MATCHES
):
    """
    Create side-by-side correspondence visualization.

    OpenCV uses BGR colors:
      Green = (0, 255, 0)
      Red   = (0, 0, 255)
    """

    selected_indices = np.asarray(selected_indices, dtype=int)

    if len(selected_indices) == 0:
        blank = np.zeros(
            (max(drone_rgb.shape[0], satellite_rgb.shape[0]), 
             drone_rgb.shape[1] + satellite_rgb.shape[1], 3),
            dtype=np.uint8
        )
        cv2.putText(
            blank, "No matches to display", (20, 40),
            cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2
        )
        return blank

    if max_display_matches is not None:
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
        cv2.DMatch(i, i, 1.0)
        for i in range(len(kp1))
    ]

    drone_bgr = cv2.cvtColor(drone_rgb, cv2.COLOR_RGB2BGR)
    satellite_bgr = cv2.cvtColor(satellite_rgb, cv2.COLOR_RGB2BGR)

    return cv2.drawMatches(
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


# ================================================================
# 13. POSITION VISUALIZATION
# ================================================================

def create_position_visualization(
    satellite_rgb,
    roi_transform,
    gps_latitude,
    gps_longitude,
    estimated_latitude,
    estimated_longitude
):
    """
    Show GPS ground-truth position and TinyRoMa estimated position
    on the satellite ROI.
    """

    display_image = cv2.cvtColor(
        satellite_rgb.copy(), cv2.COLOR_RGB2BGR
    )

    height, width = display_image.shape[:2]

    def geographic_to_pixel(latitude, longitude):
        row, col = rasterio.transform.rowcol(
            roi_transform,
            longitude,
            latitude
        )
        return int(col), int(row)

    gps_x, gps_y = geographic_to_pixel(
        gps_latitude, gps_longitude
    )

    # GPS marker: blue circle
    if 0 <= gps_x < width and 0 <= gps_y < height:
        cv2.circle(
            display_image, (gps_x, gps_y), 12,
            (255, 0, 0), -1
        )
        cv2.putText(
            display_image, "GPS",
            (gps_x + 14, gps_y - 12),
            cv2.FONT_HERSHEY_SIMPLEX, 0.7,
            (255, 0, 0), 2, cv2.LINE_AA
        )

    estimated_valid = (
        np.isfinite(estimated_latitude) and
        np.isfinite(estimated_longitude)
    )

    if estimated_valid:
        est_x, est_y = geographic_to_pixel(
            estimated_latitude, estimated_longitude
        )

        # Estimated position: red cross
        if 0 <= est_x < width and 0 <= est_y < height:
            cv2.drawMarker(
                display_image, (est_x, est_y),
                (0, 0, 255),
                markerType=cv2.MARKER_CROSS,
                markerSize=28,
                thickness=3
            )
            cv2.putText(
                display_image, "TinyRoMa Estimate",
                (est_x + 14, est_y + 25),
                cv2.FONT_HERSHEY_SIMPLEX, 0.65,
                (0, 0, 255), 2, cv2.LINE_AA
            )

        if (
            0 <= gps_x < width and 0 <= gps_y < height and
            0 <= est_x < width and 0 <= est_y < height
        ):
            cv2.line(
                display_image,
                (gps_x, gps_y),
                (est_x, est_y),
                (0, 255, 255),
                2,
                cv2.LINE_AA
            )

    return cv2.cvtColor(display_image, cv2.COLOR_BGR2RGB)


# ================================================================
# 14. SIX-IMAGE DASHBOARD (NO EXTRA PANELS OR PIPELINE TEXT)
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
    save_path
):
    """
    Dashboard contains only the six requested images.
    No frame-detail panel, TinyRoMa explanation or pipeline panel.
    """

    fig, axes = plt.subplots(2, 3, figsize=(20, 10))

    fig.suptitle(
        f"TinyRoMa SMM - Frame {frame_number}: {frame_name}",
        fontsize=16,
        fontweight="bold"
    )

    image_items = [
        (axes[0, 0], drone_rgb, "1. Drone Image"),
        (axes[0, 1], satellite_rgb, "2. Satellite ROI"),
        (
            axes[0, 2],
            cv2.cvtColor(total_matches_image, cv2.COLOR_BGR2RGB),
            "3. Total Matches (Green)"
        ),
        (
            axes[1, 0],
            cv2.cvtColor(inlier_image, cv2.COLOR_BGR2RGB),
            "4. RANSAC Inliers (Green)"
        ),
        (
            axes[1, 1],
            cv2.cvtColor(outlier_image, cv2.COLOR_BGR2RGB),
            "5. RANSAC Outliers (Red)"
        ),
        (axes[1, 2], position_image, "6. Estimated Position")
    ]

    for ax, image, title in image_items:
        ax.imshow(image)
        ax.set_title(title, fontsize=11)
        ax.axis("off")

    plt.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(save_path, dpi=130, bbox_inches="tight")
    display(fig)
    plt.close(fig)


# ================================================================
# 15. MAIN BATCH PROCESSING
# ================================================================

results = []
overall_start = time.perf_counter()
total_frames = len(synced)

print("\n" + "=" * 75)
print("STARTING TINYROMA BATCH PROCESSING")
print("Total frames:", total_frames)
print("=" * 75)

try:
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
        print(f"FRAME {frame_number}/{total_frames}: {frame_name}")
        print("=" * 75)

        try:
            # ----------------------------------------------------
            # A. LOAD DRONE IMAGE
            # ----------------------------------------------------

            drone_bgr = cv2.imread(str(frame_path))

            if drone_bgr is None:
                raise ValueError(f"Unable to read image: {frame_path}")

            drone_rgb = cv2.cvtColor(
                drone_bgr, cv2.COLOR_BGR2RGB
            )

            drone_height, drone_width = drone_rgb.shape[:2]

            print("Drone image:", drone_width, "x", drone_height)

            # ----------------------------------------------------
            # B. EXTRACT SATELLITE ROI
            # ----------------------------------------------------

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

            roi_path = (
                ROI_DIR / f"{Path(frame_name).stem}_roi.jpg"
            )

            cv2.imwrite(
                str(roi_path),
                cv2.cvtColor(satellite_rgb, cv2.COLOR_RGB2BGR)
            )

            # TinyRoMa.match() reads image paths.
            tinyroma_roi_path = (
                frame_output_dir / "02_satellite_roi.jpg"
            )

            cv2.imwrite(
                str(tinyroma_roi_path),
                cv2.cvtColor(satellite_rgb, cv2.COLOR_RGB2BGR)
            )

            # ----------------------------------------------------
            # C. TINYROMA MATCHING
            # ----------------------------------------------------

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

            print("TinyRoMa matching time:", round(matching_time, 4), "s")
            print("Total valid matches:", total_matches)

            # ----------------------------------------------------
            # D. RANSAC
            # ----------------------------------------------------

            print("\nRunning RANSAC...")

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

            # ----------------------------------------------------
            # E. LOCALIZATION ERROR
            # ----------------------------------------------------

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

                print("\nEstimated position:")
                print("Latitude:", estimated_latitude)
                print("Longitude:", estimated_longitude)
                print(
                    "Localization error:",
                    round(localization_error, 3),
                    "m"
                )
            else:
                print("\nPosition estimation failed.")

            # ----------------------------------------------------
            # F. CREATE MATCH IMAGES
            # ----------------------------------------------------

            print("\nGenerating visualizations...")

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

            # TOTAL MATCHES: GREEN
            total_matches_image = create_match_visualization(
                drone_rgb,
                satellite_rgb,
                drone_points,
                satellite_points,
                all_indices,
                line_color=(0, 255, 0)
            )

            # RANSAC INLIERS: GREEN
            inlier_image = create_match_visualization(
                drone_rgb,
                satellite_rgb,
                drone_points,
                satellite_points,
                inlier_indices,
                line_color=(0, 255, 0)
            )

            # RANSAC OUTLIERS: RED
            outlier_image = create_match_visualization(
                drone_rgb,
                satellite_rgb,
                drone_points,
                satellite_points,
                outlier_indices,
                line_color=(0, 0, 255)
            )

            # GPS VS TINYROMA ESTIMATED POSITION
            position_image = create_position_visualization(
                satellite_rgb,
                roi_transform,
                gps_latitude,
                gps_longitude,
                estimated_latitude,
                estimated_longitude
            )

            # Save individual match visualizations.
            frame_stem = Path(frame_name).stem

            total_match_path = (
                MATCH_DIR / f"{frame_stem}_total_matches.jpg"
            )
            inlier_path = (
                INLIER_OUTLIER_DIR / f"{frame_stem}_inliers.jpg"
            )
            outlier_path = (
                INLIER_OUTLIER_DIR / f"{frame_stem}_outliers.jpg"
            )
            position_path = (
                POSITION_DIR / f"{frame_stem}_position.jpg"
            )
            dashboard_path = (
                frame_output_dir / "06_six_image_dashboard.jpg"
            )

            cv2.imwrite(str(total_match_path), total_matches_image)
            cv2.imwrite(str(inlier_path), inlier_image)
            cv2.imwrite(str(outlier_path), outlier_image)
            cv2.imwrite(
                str(position_path),
                cv2.cvtColor(position_image, cv2.COLOR_RGB2BGR)
            )

            visualization_time = (
                time.perf_counter() - visualization_start
            )

            # ----------------------------------------------------
            # G. TIMING AND GPU MEMORY
            # ----------------------------------------------------

            total_frame_time = time.perf_counter() - frame_start
            gpu_info = get_gpu_memory()

            # ----------------------------------------------------
            # H. DISPLAY SIX-IMAGE DASHBOARD
            # ----------------------------------------------------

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
                dashboard_path
            )

            # ----------------------------------------------------
            # I. CONSOLE SUMMARY (NOT INSIDE THE IMAGE)
            # ----------------------------------------------------

            print("\nFrame processing summary:")
            print("Total matches:", total_matches)
            print("Inliers:", inliers)
            print("Outliers:", outliers)
            print("Inlier ratio:", round(inlier_ratio, 2), "%")
            print("ROI extraction:", round(roi_time, 4), "s")
            print("TinyRoMa matching:", round(matching_time, 4), "s")
            print(
                "RANSAC:",
                round(ransac_result["ransac_time"], 4),
                "s"
            )
            print("Visualization:", round(visualization_time, 4), "s")
            print("Total frame time:", round(total_frame_time, 4), "s")

            print("\nGPU memory:")
            print("Allocated:", round(gpu_info["allocated_gb"], 3), "GB")
            print("Reserved:", round(gpu_info["reserved_gb"], 3), "GB")
            print("Peak:", round(gpu_info["peak_allocated_gb"], 3), "GB")
            print("Free:", round(gpu_info["free_gb"], 3), "GB")

            # ----------------------------------------------------
            # J. SAVE FRAME RESULT
            # ----------------------------------------------------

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

            results_csv_path = (
                RESULTS_DIR / "tinyroma_localization_results.csv"
            )

            pd.DataFrame(results).to_csv(
                results_csv_path, index=False
            )

            print("\nResults CSV updated:", results_csv_path)
            print("Dashboard saved:", dashboard_path)

            # ----------------------------------------------------
            # K. CLEANUP
            # ----------------------------------------------------

            del drone_bgr, drone_rgb, satellite_rgb
            del total_matches_image, inlier_image, outlier_image
            del position_image
            del drone_points, satellite_points, confidence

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

            pd.DataFrame(results).to_csv(
                RESULTS_DIR / "tinyroma_localization_results.csv",
                index=False
            )

            if DEVICE == "cuda":
                torch.cuda.empty_cache()

            gc.collect()
            continue

finally:
    map_dataset.close()
    print("\nSatellite map closed.")


# ================================================================
# 16. FINAL PERFORMANCE SUMMARY
# ================================================================

overall_total_time = time.perf_counter() - overall_start

results_df = pd.DataFrame(results)

final_csv_path = (
    RESULTS_DIR / "tinyroma_localization_results.csv"
)

results_df.to_csv(final_csv_path, index=False)

if len(results_df) and "Status" in results_df.columns:
    successful = results_df[
        results_df["Status"] == "SUCCESS"
    ].copy()
else:
    successful = pd.DataFrame()

failed_count = len(results_df) - len(successful)

print("\n\n" + "=" * 75)
print("TINYROMA BATCH PROCESSING COMPLETED")
print("=" * 75)
print("Total synchronized frames requested:", total_frames)
print("Frames processed:", len(results_df))
print("Successful frames:", len(successful))
print("Failed frames:", failed_count)

if len(successful) > 0:
    print("\nMATCHING PERFORMANCE")
    for column, label in [
        ("Total_Matches", "Average total matches"),
        ("Inliers", "Average inliers"),
        ("Outliers", "Average outliers"),
        ("Inlier_Percentage", "Average inlier percentage")
    ]:
        print(label + ":", round(successful[column].mean(), 2))

    print("\nLOCALIZATION PERFORMANCE")
    valid_errors = successful["Localization_Error_m"].dropna()

    if len(valid_errors):
        print("Mean error:", round(valid_errors.mean(), 3), "m")
        print("Median error:", round(valid_errors.median(), 3), "m")
        print("Minimum error:", round(valid_errors.min(), 3), "m")
        print("Maximum error:", round(valid_errors.max(), 3), "m")
        print("Standard deviation:", round(valid_errors.std(), 3), "m")

    print("\nPROCESSING TIME")
    for column, label in [
        ("ROI_Time_s", "Average ROI extraction"),
        ("TinyRoMa_Matching_Time_s", "Average TinyRoMa matching"),
        ("RANSAC_Time_s", "Average RANSAC"),
        ("Visualization_Time_s", "Average visualization"),
        ("Total_Frame_Time_s", "Average frame processing")
    ]:
        print(label + ":", round(successful[column].mean(), 4), "s")

    print(
        "Maximum GPU peak allocated:",
        round(successful["GPU_Peak_GB"].max(), 3),
        "GB"
    )

print("\nModel initialization time:", round(model_load_time, 4), "s")
print("Overall batch time:", round(overall_total_time, 3), "s")
print("Results CSV:", final_csv_path)
print("Visualization directory:", DASHBOARD_DIR)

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

summary_path = RESULTS_DIR / "tinyroma_performance_summary.csv"
pd.DataFrame([summary]).to_csv(summary_path, index=False)

print("Performance summary:", summary_path)
print("\nTinyRoMa batch pipeline finished.")
