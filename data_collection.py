import cv2
# pyrefly: ignore[missing-import]
import mediapipe as mp
import numpy as np
import math
import time
import os

# Initialize webcam
cap = cv2.VideoCapture(0)

# Initialize MediaPipe Hand Detection
mp_hands = mp.solutions.hands

detector = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=1,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
)

# Image settings
offset = 20
imgSize = 300

# Dataset settings: save inside the same directory where this script is located
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
folder = os.path.join(SCRIPT_DIR, "dataset", "O")
counter = 0

# Create dataset folder if not exists
os.makedirs(folder, exist_ok=True)
print(f"[INFO] Saving images to: {folder}")
print("[INFO] Click on the 'Image' webcam window and press 's' (or 'S') to save an image.")

# Distinct BGR colors and landmark connections for each finger and palm
# This helps the CNN model clearly distinguish every individual finger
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

# Map each landmark index (0-20) to its corresponding finger color
LANDMARK_COLORS = {
    0: (80, 80, 80),       # Wrist (Dark Gray)
    1: (0, 0, 255), 2: (0, 0, 255), 3: (0, 0, 255), 4: (0, 0, 255),               # Thumb (Red)
    5: (0, 200, 0), 6: (0, 200, 0), 7: (0, 200, 0), 8: (0, 200, 0),               # Index (Green)
    9: (255, 0, 0), 10: (255, 0, 0), 11: (255, 0, 0), 12: (255, 0, 0),            # Middle (Blue)
    13: (0, 215, 255), 14: (0, 215, 255), 15: (0, 215, 255), 16: (0, 215, 255),   # Ring (Yellow)
    17: (255, 0, 255), 18: (255, 0, 255), 19: (255, 0, 255), 20: (255, 0, 255)    # Pinky (Magenta)
}


def draw_color_coded_hand(canvas, points):
    """Draws each finger with a unique color so a model can distinguish them."""
    # 1. Draw bones/connections per finger
    for finger_data in FINGER_CONNECTIONS.values():
        color = finger_data["color"]
        for start_idx, end_idx in finger_data["connections"]:
            cv2.line(canvas, points[start_idx], points[end_idx], color, 3)

    # 2. Draw joint landmarks on top
    for idx, pt in enumerate(points):
        color = LANDMARK_COLORS.get(idx, (0, 0, 0))
        # Draw a slightly larger circle for fingertips (4, 8, 12, 16, 20)
        radius = 6 if idx in (4, 8, 12, 16, 20) else 4
        cv2.circle(canvas, pt, radius, color, cv2.FILLED)
        cv2.circle(canvas, pt, radius, (0, 0, 0), 1)  # Subtle black outline for contrast


while True:

    success, img = cap.read()

    if not success:
        print("Failed to capture webcam image.")
        break

    # Convert BGR to RGB
    imgRGB = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    # Process hand detection
    results = detector.process(imgRGB)

    # Track whether a valid imgWhite was generated in this frame
    hand_ready = False

    if results.multi_hand_landmarks:

        for hand_landmarks in results.multi_hand_landmarks:

            h, w, c = img.shape

            # Create a pure white canvas of the same size as the webcam frame
            # to draw ONLY the color-coded hand skeleton
            imgSkeleton = np.ones((h, w, c), np.uint8) * 255

            # Get landmark coordinates
            xList = []
            yList = []
            points = []

            for lm in hand_landmarks.landmark:

                cx = int(lm.x * w)
                cy = int(lm.y * h)

                xList.append(cx)
                yList.append(cy)
                points.append((cx, cy))

            # Calculate bounding box
            x = min(xList)
            y = min(yList)

            x2 = max(xList)
            y2 = max(yList)

            wBox = x2 - x
            hBox = y2 - y

            # Add offset
            x1 = max(0, x - offset)
            y1 = max(0, y - offset)

            x2 = min(w, x2 + offset)
            y2 = min(h, y2 + offset)

            # Draw color-coded fingers on both the live feed and the blank skeleton canvas
            draw_color_coded_hand(img, points)
            draw_color_coded_hand(imgSkeleton, points)

            # Draw bounding box ONLY on the live display image
            cv2.rectangle(
                img,
                (x1, y1),
                (x2, y2),
                (255, 0, 255),
                2
            )

            # Crop hand region from the skeleton-only canvas
            imgCrop = imgSkeleton[y1:y2, x1:x2]

            if imgCrop.size == 0 or imgCrop.shape[0] == 0 or imgCrop.shape[1] == 0:
                continue

            # Create white background for the 300x300 output image
            imgWhite = np.ones(
                (imgSize, imgSize, 3),
                np.uint8
            ) * 255

            imgCropShape = imgCrop.shape

            # Calculate aspect ratio
            aspectRatio = imgCropShape[0] / imgCropShape[1]

            if aspectRatio > 1:

                k = imgSize / imgCropShape[0]

                wCal = min(imgSize, math.ceil(k * imgCropShape[1]))

                imgResize = cv2.resize(
                    imgCrop,
                    (wCal, imgSize)
                )

                wGap = (imgSize - wCal) // 2

                imgWhite[
                    :, wGap:wGap + wCal
                ] = imgResize

            else:

                k = imgSize / imgCropShape[1]

                hCal = min(imgSize, math.ceil(k * imgCropShape[0]))

                imgResize = cv2.resize(
                    imgCrop,
                    (imgSize, hCal)
                )

                hGap = (imgSize - hCal) // 2

                imgWhite[
                    hGap:hGap + hCal, :
                ] = imgResize

            hand_ready = True

            # Display images
            cv2.imshow("ImageCrop", imgCrop)
            cv2.imshow("ImageWhite", imgWhite)

    # Show saved counter on live feed so you get visual feedback
    cv2.putText(
        img,
        f"Saved: {counter} (Press 'S' to save)",
        (10, 35),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (0, 200, 0),
        2
    )

    # Display original webcam
    cv2.imshow("Image", img)

    # Keyboard input (mask with 0xFF for cross-platform compatibility)
    key = cv2.waitKey(1) & 0xFF

    # Save image when 's' or 'S' is pressed (handles Caps Lock being on)
    if key in (ord("s"), ord("S")):
        if hand_ready:
            filename = os.path.join(folder, f"Image_{int(time.time() * 1000)}.jpg")
            saved = cv2.imwrite(filename, imgWhite)
            if saved:
                counter += 1
                print(f"Image Saved ({counter}): {filename}")
            else:
                print(f"[ERROR] cv2.imwrite failed to save to: {filename}")
        else:
            print("[WARNING] 'S' pressed, but no hand is currently detected in frame!")

    # Exit when ESC is pressed
    if key == 27:
        break

# Release resources
cap.release()
detector.close()
cv2.destroyAllWindows()