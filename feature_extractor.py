import cv2
import numpy as np


# Distinct BGR colors and landmark connections for each finger and palm
# Shared by both data collection and live webcam testing so skeletons match 100%
FINGER_CONNECTIONS = {
    "Thumb": {
        "connections": [(0, 1), (1, 2), (2, 3), (3, 4)],
        "color": (0, 0, 255)      # Red
    },
    "Index": {
        "connections": [(0, 5), (5, 6), (6, 7), (7, 8)],
        "color": (0, 200, 0)      # Green
    },
    "Middle": {
        "connections": [(9, 10), (10, 11), (11, 12)],
        "color": (255, 0, 0)      # Blue
    },
    "Ring": {
        "connections": [(13, 14), (14, 15), (15, 16)],
        "color": (0, 215, 255)    # Yellow / Gold
    },
    "Pinky": {
        "connections": [(0, 17), (17, 18), (18, 19), (19, 20)],
        "color": (255, 0, 255)    # Magenta
    },
    "Palm": {
        "connections": [(5, 9), (9, 13), (13, 17)],
        "color": (128, 128, 128)  # Gray
    }
}

LANDMARK_COLORS = {
    0: (80, 80, 80),       # Wrist (Dark Gray)
    1: (0, 0, 255), 2: (0, 0, 255), 3: (0, 0, 255), 4: (0, 0, 255),               # Thumb (Red)
    5: (0, 200, 0), 6: (0, 200, 0), 7: (0, 200, 0), 8: (0, 200, 0),               # Index (Green)
    9: (255, 0, 0), 10: (255, 0, 0), 11: (255, 0, 0), 12: (255, 0, 0),            # Middle (Blue)
    13: (0, 215, 255), 14: (0, 215, 255), 15: (0, 215, 255), 16: (0, 215, 255),   # Ring (Yellow)
    17: (255, 0, 255), 18: (255, 0, 255), 19: (255, 0, 255), 20: (255, 0, 255)    # Pinky (Magenta)
}

FINGER_NAMES = ["Thumb", "Index", "Middle", "Ring", "Pinky"]


def draw_color_coded_hand(canvas, points):
    """Draws each finger with a unique color and larger fingertip circles."""
    for finger_data in FINGER_CONNECTIONS.values():
        color = finger_data["color"]
        for start_idx, end_idx in finger_data["connections"]:
            cv2.line(canvas, points[start_idx], points[end_idx], color, 3)

    for idx, pt in enumerate(points):
        color = LANDMARK_COLORS.get(idx, (0, 0, 0))
        radius = 6 if idx in (4, 8, 12, 16, 20) else 4
        cv2.circle(canvas, pt, radius, color, cv2.FILLED)
        cv2.circle(canvas, pt, radius, (0, 0, 0), 1)


def extract_hand_features(img_white, return_summary=False):
    """
    Extracts a 68-dimensional geometric feature vector from a 300x300 color-coded
    skeleton image (imgWhite):
      - Position of each finger (tip, extreme point, centroid, bounding box relative to palm & wrist)
      - Open vs. Closed state of each finger (including Thumb open/closed)
      - Horizontal vs. Vertical orientation of each finger (angle, binary flag)
      - Total number of open fingers (0 to 5)
      - Pairwise inter-fingertip distances (10 features)
      - Knuckle-vs-Tip crossing & overlap features between Index & Middle (5 features to
        explicitly separate crossed 'R' vs touching 'U' vs spread 'V')
    """
    if img_white is None or img_white.size == 0:
        return (None, None) if return_summary else None

    # Ensure standard 300x300 size
    if img_white.shape[0] != 300 or img_white.shape[1] != 300:
        img = cv2.resize(img_white, (300, 300))
    else:
        img = img_white

    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)

    # 1. Segment each color-coded finger in HSV space
    red1 = cv2.inRange(hsv, np.array([0, 120, 100]), np.array([10, 255, 255]))
    red2 = cv2.inRange(hsv, np.array([170, 120, 100]), np.array([180, 255, 255]))
    masks = {
        "Thumb": cv2.bitwise_or(red1, red2),
        "Index": cv2.inRange(hsv, np.array([45, 100, 80]), np.array([75, 255, 255])),
        "Middle": cv2.inRange(hsv, np.array([105, 120, 100]), np.array([135, 255, 255])),
        "Ring": cv2.inRange(hsv, np.array([18, 120, 120]), np.array([38, 255, 255])),
        "Pinky": cv2.inRange(hsv, np.array([140, 100, 100]), np.array([165, 255, 255])),
    }

    # 2. Segment the Gray Palm Bar (morphological open removes 1px black circle borders)
    b, g, r = cv2.split(img.astype(np.int16))
    diff = np.maximum(np.maximum(r, g), b) - np.minimum(np.minimum(r, g), b)
    mean_val = (r + g + b) / 3.0
    palm_mask = ((diff < 25) & (mean_val > 95) & (mean_val < 165)).astype(np.uint8) * 255
    palm_mask = cv2.morphologyEx(palm_mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))

    py, px = np.where(palm_mask > 0)
    if len(px) > 10:
        palm_cx, palm_cy = float(np.mean(px)), float(np.mean(py))
        palm_xmin, palm_xmax = float(np.min(px)), float(np.max(px))
        palm_ymin, palm_ymax = float(np.min(py)), float(np.max(py))
        palm_width = max(20.0, palm_xmax - palm_xmin)
    else:
        palm_cx, palm_cy = 150.0, 150.0
        palm_xmin, palm_xmax = 80.0, 220.0
        palm_ymin, palm_ymax = 140.0, 160.0
        palm_width = 140.0

    # 3. Locate Wrist (bottom-most non-white skeleton pixel) and overall hand dimensions
    non_white = ((r < 240) | (g < 240) | (b < 240)).astype(np.uint8)
    hy, hx = np.where(non_white > 0)
    if len(hx) > 20:
        wrist_idx = np.argmax(hy)
        wrist_x, wrist_y = float(hx[wrist_idx]), float(hy[wrist_idx])
        hand_h = max(30.0, float(np.max(hy) - np.min(hy)))
        hand_w = max(30.0, float(np.max(hx) - np.min(hx)))
    else:
        return (None, None) if return_summary else None

    palm_wrist_dist = max(30.0, float(np.hypot(palm_cx - wrist_x, palm_cy - wrist_y)))

    features = []
    summary = {}
    tips = {}
    centroids = {}

    # 4. Extract Per-Finger Features (5 fingers x 10 features = 50 features)
    for name in FINGER_NAMES:
        mask = masks[name]
        fy, fx = np.where(mask > 0)

        if len(fx) < 5:
            features.extend([0.0] * 10)
            tips[name] = (palm_cx, palm_cy)
            centroids[name] = (palm_cx, palm_cy)
            summary[name] = {
                "open": 0,
                "orientation": "Vertical",
                "angle_deg": 90.0,
                "aspect_ratio": 1.0,
                "tip": (int(palm_cx), int(palm_cy))
            }
            continue

        # A. Fingertip position via Distance Transform (finds center of radius=6 fingertip circle)
        dist_map = cv2.distanceTransform(mask, cv2.DIST_L2, 5)
        _, _, _, max_loc = cv2.minMaxLoc(dist_map)
        tip_x, tip_y = float(max_loc[0]), float(max_loc[1])
        tips[name] = (tip_x, tip_y)

        # B. Extreme point of finger (furthest pixel from the wrist)
        dists_from_wrist = np.hypot(fx - wrist_x, fy - wrist_y)
        far_idx = np.argmax(dists_from_wrist)
        far_x, far_y = float(fx[far_idx]), float(fy[far_idx])

        # C. Finger Centroid & Bounding Box
        cx, cy = float(np.mean(fx)), float(np.mean(fy))
        centroids[name] = (cx, cy)
        bw = float(np.max(fx) - np.min(fx) + 1)
        bh = float(np.max(fy) - np.min(fy) + 1)
        aspect_ratio = bw / max(1.0, bh)

        # D. Orientation Angle via PCA (0 deg = Horizontal, 90 deg = Vertical)
        pts = np.column_stack((fx, fy)).astype(np.float32)
        _, eigenvectors, _ = cv2.PCACompute2(pts, mean=None)
        vx, vy = float(eigenvectors[0][0]), float(eigenvectors[0][1])
        angle_rad = float(np.arctan2(abs(vy), abs(vx)))
        angle_deg = float(np.degrees(angle_rad))
        is_vertical = 1.0 if angle_deg >= 45.0 else 0.0
        orient_label = "Vertical" if is_vertical == 1.0 else "Horizontal"

        # E. Open vs. Closed classification
        tip_palm_dist = float(np.hypot(tip_x - palm_cx, tip_y - palm_cy)) / palm_wrist_dist
        tip_far_gap = float(np.hypot(tip_x - far_x, tip_y - far_y))

        if name == "Thumb":
            outside_x = (tip_x > palm_xmax + 0.15 * palm_width) or (tip_x < palm_xmin - 0.15 * palm_width)
            high_above = (palm_cy - tip_y) > 0.35 * palm_wrist_dist
            is_open = 1.0 if (outside_x or high_above) else 0.0
        else:
            tip_at_extremity = tip_far_gap < 25.0
            tip_above_palm = (palm_cy - tip_y) > 0.35 * palm_wrist_dist
            tip_far_sideways = abs(tip_x - palm_cx) > 0.65 * palm_wrist_dist
            is_open = 1.0 if (tip_at_extremity and (tip_above_palm or tip_far_sideways)) else 0.0

        # Append 10 normalized features for this finger
        features.extend([
            (tip_x - palm_cx) / 150.0,       # 1. Normalized fingertip X relative to palm center
            (tip_y - palm_cy) / 150.0,       # 2. Normalized fingertip Y relative to palm center
            (cx - palm_cx) / 150.0,          # 3. Normalized finger centroid X
            (cy - palm_cy) / 150.0,          # 4. Normalized finger centroid Y
            (far_x - wrist_x) / 150.0,       # 5. Extreme point X relative to wrist
            (far_y - wrist_y) / 150.0,       # 6. Extreme point Y relative to wrist
            tip_palm_dist,                   # 7. Normalized Euclidean distance from tip to palm
            is_open,                         # 8. Binary: Is finger Open (1.0) or Closed (0.0)
            is_vertical,                     # 9. Binary: Is finger Vertical (1.0) or Horizontal (0.0)
            angle_deg / 90.0                 # 10. Continuous orientation angle (0.0=Horiz to 1.0=Vert)
        ])

        summary[name] = {
            "open": int(is_open),
            "orientation": orient_label,
            "angle_deg": round(angle_deg, 1),
            "aspect_ratio": round(aspect_ratio, 2),
            "tip": (int(tip_x), int(tip_y))
        }

    # 5. Global Hand & Inter-Finger Features (18 features)
    open_fingers_count = sum(summary[f]["open"] for f in FINGER_NAMES)
    thumb_open = float(summary["Thumb"]["open"])

    # Global hand geometry (3 features)
    features.extend([
        float(open_fingers_count) / 5.0,     # 51. Total open fingers count (normalized 0.0 to 1.0)
        thumb_open,                          # 52. Explicit thumb open/closed state
        hand_w / hand_h                      # 53. Overall hand bounding box aspect ratio
    ])

    # Pairwise Euclidean distances between all 5 fingertips (10 features)
    for i in range(len(FINGER_NAMES)):
        for j in range(i + 1, len(FINGER_NAMES)):
            p1 = tips[FINGER_NAMES[i]]
            p2 = tips[FINGER_NAMES[j]]
            dist = float(np.hypot(p1[0] - p2[0], p1[1] - p2[1])) / 150.0
            features.append(dist)

    # 6. Explicit Finger Crossing & Spread Features (5 features: distinguishes 'R' vs 'U' vs 'V')
    idx_tip_x, idx_tip_y = tips["Index"]
    mid_tip_x, mid_tip_y = tips["Middle"]

    # Signed horizontal & vertical gap between Index tip and Middle tip
    signed_tip_dx = (idx_tip_x - mid_tip_x) / palm_width
    signed_tip_dy = (idx_tip_y - mid_tip_y) / palm_wrist_dist

    # Compare horizontal order of Index vs Middle at the knuckle (palm bar) vs at the fingertips:
    # If the sign flips between the knuckle and the fingertip, the two fingers are CROSSED ('R')!
    my, mx = np.where(masks["Middle"] > 0)
    iy, ix = np.where(masks["Index"] > 0)
    if len(mx) > 5 and len(ix) > 5:
        mid_knuckle_y = float(np.max(my))
        mid_knuckle_x = float(np.mean(mx[my >= mid_knuckle_y - 10]))
        idx_band = ix[(iy >= mid_knuckle_y - 15) & (iy <= mid_knuckle_y + 15)]
        idx_knuckle_x = float(np.mean(idx_band)) if len(idx_band) > 0 else centroids["Index"][0]
        knuckle_dx = idx_knuckle_x - mid_knuckle_x
    else:
        knuckle_dx = centroids["Index"][0] - centroids["Middle"][0]

    tip_dx = idx_tip_x - mid_tip_x
    is_crossed = 1.0 if (knuckle_dx * tip_dx < 0) else 0.0

    # Pixel overlap between dilated Index mask and Middle mask (touching/crossed vs spread apart)
    kernel_dilate = np.ones((7, 7), np.uint8)
    idx_dilated = cv2.dilate(masks["Index"], kernel_dilate)
    mid_dilated = cv2.dilate(masks["Middle"], kernel_dilate)
    overlap_pixels = float(np.sum((idx_dilated > 0) & (mid_dilated > 0))) / 500.0

    # Angle difference between Index and Middle fingers
    idx_mid_angle_diff = (summary["Index"]["angle_deg"] - summary["Middle"]["angle_deg"]) / 90.0

    features.extend([
        signed_tip_dx,                       # 64. Signed horizontal offset between Index & Middle tips
        signed_tip_dy,                       # 65. Signed vertical offset between Index & Middle tips
        is_crossed,                          # 66. Binary flag: 1.0 if Index & Middle are crossed ('R'), 0.0 otherwise
        overlap_pixels,                      # 67. Mask contact/overlap between Index & Middle
        idx_mid_angle_diff                   # 68. Orientation difference between Index & Middle
    ])

    feature_vector = np.array(features, dtype=np.float32)

    if return_summary:
        summary["total_open_fingers"] = open_fingers_count
        summary["index_middle_crossed"] = bool(is_crossed == 1.0)
        summary["index_middle_tip_dist_px"] = round(float(np.hypot(idx_tip_x - mid_tip_x, idx_tip_y - mid_tip_y)), 1)
        summary["index_middle_signed_dx_px"] = round(float(tip_dx), 1)
        summary["index_middle_overlap"] = round(overlap_pixels, 3)
        return feature_vector, summary

    return feature_vector