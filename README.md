# ✋ Sign Language to Sentence Builder (Hand Gesture Recognition using MLP)

A real-time **Sign Language Alphabet Recognition** system that detects hand gestures from a webcam, recognizes them using a trained **MLP (Multi-Layer Perceptron)** neural network, and builds complete sentences with **auto-correction** support.

> The system supports **all 26 American Sign Language (ASL) alphabets (A–Z)**.

---

## 📌 Table of Contents

- [How It Works (Simple Explanation)](#-how-it-works-simple-explanation)
- [Project Pipeline (Step by Step)](#-project-pipeline-step-by-step)
- [Files in This Project](#-files-in-this-project)
- [Technologies and Libraries Used](#-technologies-and-libraries-used)
- [Feature Extraction (How the Model Sees a Hand)](#-feature-extraction-how-the-model-sees-a-hand)
- [Feature Scaling](#-feature-scaling)
- [How the Model Differentiates Between Gestures](#-how-the-model-differentiates-between-gestures)
- [MLP Model Architecture](#-mlp-model-architecture)
- [Dataset Details](#-dataset-details)
- [Model Performance](#-model-performance)
- [Auto-Correct System](#-auto-correct-system)
- [How to Run the Project](#-how-to-run-the-project)
- [Screenshots / UI Description](#-screenshots--ui-description)
- [Future Improvements](#-future-improvements)

---

## 🧠 How It Works (Simple Explanation)

1. **Your webcam captures your hand** in real time.
2. **MediaPipe** detects 21 hand landmarks (joint points) on your hand.
3. A **color-coded skeleton** is drawn on a white background — each finger gets a unique color (Red for Thumb, Green for Index, Blue for Middle, Yellow for Ring, Magenta for Pinky, Gray for Palm).
4. The **Feature Extractor** analyzes this skeleton image and creates a **68-number feature vector** describing the hand pose.
5. The **MLP classifier** takes these 68 numbers and predicts which alphabet (A–Z) you are showing.
6. The predicted letters are combined into **words and sentences** with **auto-correction**.

---

## 🔄 Project Pipeline (Step by Step)

```
┌──────────────────────────────────────────────────────────────────────┐
│                        COMPLETE PROJECT FLOW                        │
├──────────────────────────────────────────────────────────────────────┤
│                                                                      │
│  STEP 1: DATA COLLECTION (data_collection.py)                        │
│  ┌───────────┐    ┌──────────────┐    ┌──────────────┐               │
│  │  Webcam    │───>│  MediaPipe   │───>│  Color-Coded │               │
│  │  Feed      │    │  Hand Detect │    │  Skeleton    │               │
│  └───────────┘    └──────────────┘    └──────┬───────┘               │
│                                              │                       │
│                                    ┌─────────▼─────────┐             │
│                                    │  Crop + Resize to  │             │
│                                    │  300x300 White Bg   │            │
│                                    └─────────┬─────────┘             │
│                                              │                       │
│                                    ┌─────────▼─────────┐             │
│                                    │  Save to dataset/  │             │
│                                    │  {A,B,C,...,Z}/    │             │
│                                    └───────────────────┘             │
│                                                                      │
│  STEP 2: TRAINING (train_mlp.py)                                     │
│  ┌───────────────┐    ┌──────────────┐    ┌──────────────┐           │
│  │ Load Dataset   │───>│  Extract 68  │───>│ StandardScaler│          │
│  │ Images         │    │  Features    │    │ (zero mean,   │          │
│  └───────────────┘    └──────────────┘    │  unit variance)│         │
│                                           └──────┬───────┘           │
│                                                  │                   │
│                                        ┌─────────▼─────────┐        │
│                                        │  Train MLP Model   │        │
│                                        │  (128-64-32 layers)│        │
│                                        └─────────┬─────────┘        │
│                                                  │                   │
│                                        ┌─────────▼─────────┐        │
│                                        │  Save model bundle │        │
│                                        │  (hand_gesture_    │        │
│                                        │   mlp.pkl)         │        │
│                                        └───────────────────┘        │
│                                                                      │
│  STEP 3: LIVE TESTING (test_live_mlp.py)                             │
│  ┌───────────┐    ┌──────────┐    ┌──────────┐    ┌───────────┐     │
│  │  Webcam   │───>│ MediaPipe│───>│ Extract  │───>│ MLP Model │     │
│  │  Feed     │    │ Skeleton │    │ Features │    │ Predict   │     │
│  └───────────┘    └──────────┘    └──────────┘    └─────┬─────┘     │
│                                                         │           │
│                                               ┌─────────▼─────────┐ │
│                                               │ Build Sentence +  │ │
│                                               │ Auto-Correct Word │ │
│                                               └───────────────────┘ │
└──────────────────────────────────────────────────────────────────────┘
```

---

## 📁 Files in This Project

| File | What It Does | Run It? |
|------|-------------|---------|
| `data_collection.py` | Opens webcam, detects hand using MediaPipe, draws a color-coded skeleton on a white background, and saves the 300×300 images into `dataset/{letter}/` folders when you press **S**. | ✅ Yes — Run **1st** to collect dataset images |
| `feature_extractor.py` | A **shared utility module** (library file). Takes a 300×300 skeleton image and extracts a **68-dimensional feature vector** using computer vision techniques (HSV color segmentation, distance transform, PCA, etc.). Also contains the color-coded hand drawing function. | ❌ **No — Do NOT run this directly.** It is automatically imported by `train_mlp.py` and `test_live_mlp.py`. |
| `train_mlp.py` | Loads all dataset images, calls `feature_extractor.py` to extract features, applies **StandardScaler**, trains an **MLP classifier** (128→64→32 neurons), evaluates accuracy, and saves the model as `hand_gesture_mlp.pkl`. | ✅ Yes — Run **2nd** (after data collection) |
| `test_live_mlp.py` | Runs a full **Tkinter GUI application** with live webcam feed. Uses `feature_extractor.py` for real-time feature extraction and the trained model for gesture prediction. Includes a 3-second timed sentence builder and a hybrid auto-correct engine. | ✅ Yes — Run **3rd** (after training) |
| `hand_gesture_mlp.pkl` | The saved trained model bundle (contains the MLP model + StandardScaler + class names). Automatically created by running `train_mlp.py`. | ❌ No — This is a data file, not a script |
| `training_results.txt` | Saved training summary, hyperparameters, 26-class classification report, and confusion matrix (99.92% test accuracy). | ❌ No — Generated evaluation report |
| `confusion_matrix.png` | Visual confusion matrix plot (`MLP Confusion Matrix (Test Accuracy: 99.92%)`) across all 26 classes. | ❌ No — Generated evaluation chart |
| `requirements.txt` | Lists all Python libraries needed to run this project. | ❌ No — Used by `pip install -r requirements.txt` |
| `dataset/` | Contains 26 subfolders (`A–Z`), each with ~500 skeleton images (13,133 images total). | ❌ No — This is the image dataset folder |

### 🔗 How `feature_extractor.py` Connects Everything

`feature_extractor.py` is the **backbone/helper module** of this project. You never run it on its own — instead, the other scripts **import and use** its functions automatically:

```
feature_extractor.py (SHARED UTILITY — never run directly)
    │
    ├──── imported by train_mlp.py
    │         └── uses extract_hand_features() to convert each dataset image into 68 numbers
    │
    └──── imported by test_live_mlp.py
              ├── uses draw_color_coded_hand() to draw the colored skeleton on the webcam frame
              └── uses extract_hand_features() to convert the live hand skeleton into 68 numbers
```

**What `feature_extractor.py` provides to other scripts:**

| Function / Variable | Used By | What It Does |
|---------------------|---------|-------------|
| `extract_hand_features()` | `train_mlp.py`, `test_live_mlp.py` | Takes a 300×300 skeleton image → returns a 68-number feature vector |
| `draw_color_coded_hand()` | `test_live_mlp.py` | Draws the color-coded hand skeleton (each finger in a unique color) on any image |
| `FINGER_NAMES` | `test_live_mlp.py` | List of finger names: `["Thumb", "Index", "Middle", "Ring", "Pinky"]` |
| `FINGER_CONNECTIONS` | (internal) | Defines which landmarks connect to form each finger's bone structure |
| `LANDMARK_COLORS` | (internal) | Maps each of the 21 hand landmarks to its finger's color |

---

## 🛠️ Technologies and Libraries Used

| Library / Tool | Version | What It Is Used For |
|----------------|---------|-------------------|
| **Python** | 3.12 | Main programming language |
| **OpenCV** (`opencv-python`) | 4.10.0 | Reading webcam frames, image processing, drawing skeletons, color segmentation, distance transform, PCA, morphological operations |
| **MediaPipe** | 0.10.21 | Detecting 21 hand landmarks (joint positions) from webcam video in real time |
| **NumPy** | 1.26.4 | Array operations, math calculations for feature extraction |
| **scikit-learn** | ≥1.3.0 | MLP neural network model (`MLPClassifier`), `StandardScaler` for feature scaling, `LabelEncoder`, `train_test_split`, accuracy metrics |
| **joblib** | ≥1.3.0 | Saving and loading the trained model bundle (`.pkl` file) |
| **Pillow** (`PIL`) | ≥10.0.0 | Converting OpenCV images to Tkinter-compatible format for the GUI |
| **Tkinter** | Built-in | Building the desktop GUI (buttons, labels, video display, progress bar) |
| **pyspellchecker** | ≥0.8.0 | English dictionary spell checking for the auto-correct feature (Levenshtein distance based) |
| **difflib** | Built-in | Fuzzy string matching for finding closest words in the priority vocabulary |
| **re** | Built-in | Regular expressions for collapsing repeated letters in auto-correct |

---

## 🔍 Feature Extraction (How the Model Sees a Hand)

The model does **NOT** look at raw pixels. Instead, the `feature_extractor.py` extracts a **68-dimensional numeric feature vector** from each 300×300 skeleton image. Here is exactly what those 68 numbers represent:

### Per-Finger Features (5 fingers × 10 features = 50 features)

For each finger (Thumb, Index, Middle, Ring, Pinky), these 10 numbers are calculated:

| # | Feature | How It Is Calculated |
|---|---------|---------------------|
| 1 | **Fingertip X position** (relative to palm center) | Uses **Distance Transform** (`cv2.distanceTransform`) on the finger's color mask to find the center of the largest circle (the fingertip dot). Normalized by dividing by 150. |
| 2 | **Fingertip Y position** (relative to palm center) | Same as above but for Y coordinate. |
| 3 | **Finger centroid X** (relative to palm center) | Mean X of all pixels belonging to that finger's color. |
| 4 | **Finger centroid Y** (relative to palm center) | Mean Y of all pixels belonging to that finger's color. |
| 5 | **Extreme point X** (relative to wrist) | The pixel of that finger farthest from the wrist (using Euclidean distance). |
| 6 | **Extreme point Y** (relative to wrist) | Same as above but for Y. |
| 7 | **Tip-to-palm distance** | Euclidean distance from fingertip to palm center, normalized by palm-to-wrist distance. |
| 8 | **Open / Closed flag** | Binary value: **1.0** if finger is open (extended), **0.0** if closed (curled). |
| 9 | **Vertical / Horizontal flag** | Binary value: **1.0** if finger is vertical, **0.0** if horizontal. Based on PCA orientation angle (threshold at 45°). |
| 10 | **Orientation angle** | Continuous value from 0.0 (horizontal) to 1.0 (vertical). Calculated using **PCA** (`cv2.PCACompute2`) on the finger's pixel coordinates. |

### Global Hand Features (3 features)

| # | Feature | Description |
|---|---------|-------------|
| 51 | **Total open fingers count** | Number of fingers that are open, divided by 5 (so range is 0.0 to 1.0). |
| 52 | **Thumb open/closed** | Explicit binary flag just for the thumb. |
| 53 | **Hand aspect ratio** | Width ÷ Height of the overall hand bounding box. |

### Pairwise Fingertip Distances (10 features)

| # | Feature | Description |
|---|---------|-------------|
| 54–63 | **All 10 pairwise distances** | Euclidean distance between every pair of fingertips (Thumb↔Index, Thumb↔Middle, Thumb↔Ring, Thumb↔Pinky, Index↔Middle, Index↔Ring, Index↔Pinky, Middle↔Ring, Middle↔Pinky, Ring↔Pinky). Normalized by dividing by 150. |

### Index–Middle Crossing & Spread Features (5 features)

These 5 special features help the model tell apart gestures where Index and Middle fingers interact differently (like **R** = crossed, **U** = touching, **V** = spread):

| # | Feature | Description |
|---|---------|-------------|
| 64 | **Signed horizontal offset** between Index and Middle tips | Positive = Index is to the right of Middle, Negative = to the left. |
| 65 | **Signed vertical offset** between Index and Middle tips | How much higher/lower Index tip is compared to Middle tip. |
| 66 | **Crossed flag** | **1.0** if Index and Middle fingers are crossed (the horizontal order flips between knuckle and fingertip = the letter R). **0.0** otherwise. |
| 67 | **Mask overlap** | How much the dilated Index mask and Middle mask overlap in pixels. High overlap = touching (U), low overlap = spread (V). |
| 68 | **Angle difference** | Difference in PCA orientation angle between Index and Middle fingers. |

### How Each Finger Is Segmented

Each finger is drawn in a **unique color** on the skeleton image. The feature extractor uses **HSV color segmentation** (`cv2.inRange`) to isolate each finger:

| Finger | Color (BGR) | Visual Color |
|--------|-------------|-------------|
| Thumb | (0, 0, 255) | 🔴 Red |
| Index | (0, 200, 0) | 🟢 Green |
| Middle | (255, 0, 0) | 🔵 Blue |
| Ring | (0, 215, 255) | 🟡 Yellow/Gold |
| Pinky | (255, 0, 255) | 🟣 Magenta |
| Palm | (128, 128, 128) | ⚫ Gray |
| Wrist | (80, 80, 80) | ⚫ Dark Gray |

---

## ⚖️ Feature Scaling

### What Scaling Method Is Used?

This project uses **StandardScaler** from scikit-learn (also called **Z-score normalization** or **Standardization**).

### What Does StandardScaler Do?

For each of the 68 features, it transforms the values so that:

- **Mean becomes 0** (centers the data)
- **Standard deviation becomes 1** (scales the data)

The formula for each feature is:

$$z = \frac{x - \mu}{\sigma}$$

Where:
- $x$ = original feature value
- $\mu$ = mean of that feature across all training samples
- $\sigma$ = standard deviation of that feature across all training samples
- $z$ = the new scaled value

### Why Is StandardScaler Used?

- The 68 features have **different ranges** (some are 0 to 1, some are angles 0 to 90, some are pixel distances 0 to 300+).
- MLP neural networks work best when all input features are on a **similar scale**.
- Without scaling, features with larger values would **dominate** the learning, and features with small values would be ignored.
- StandardScaler ensures **every feature contributes equally** to the model's learning.

### Where Is Scaling Applied?

- **During training** (`train_mlp.py`): `scaler.fit_transform(X_train)` learns the mean and std from training data and transforms it.
- **During testing** (`train_mlp.py`): `scaler.transform(X_test)` uses the **same** mean and std from training (no re-fitting — this prevents data leakage).
- **During live prediction** (`test_live_mlp.py`): The saved scaler from the model bundle is used to transform live features before prediction.

### Additional Normalization Inside Feature Extractor

Even before StandardScaler, many features are **manually normalized** during extraction:
- Fingertip positions are divided by **150** (half of the 300×300 image size).
- Tip-to-palm distance is divided by **palm-to-wrist distance** (scale-invariant).
- Open finger count is divided by **5** (range 0.0 to 1.0).
- Orientation angle is divided by **90** (range 0.0 to 1.0).

This two-step normalization (manual + StandardScaler) gives the MLP very clean, well-scaled input data.

---

## 🤖 How the Model Differentiates Between Gestures

The MLP model uses the 68 features to tell apart all 26 ASL alphabet gestures (`A–Z`). Here is how each gesture has a unique "fingerprint" in the feature space:

| Gesture | Key Distinguishing Features |
|---------|---------------------------|
| **A** | All 4 fingers closed (open count = 0), thumb resting upright to the side. Compact hand. |
| **B** | All 4 fingers open and vertical, thumb closed against palm. High open count (4), all tip-to-palm distances are large. |
| **C** | Thumb and fingers curved into an arc with an open gap between thumb and fingertips. Moderate tip-to-palm distances and distinct aspect ratio. |
| **D** | Only Index finger is open and pointing up. Open count = 1, only Index tip-to-palm distance is large. |
| **E** | All fingers curled/closed tightly toward the palm, thumb tucked underneath. Very low tip-to-palm distances for all fingers. |
| **F** | Thumb and Index tips touch to form a circle while Middle, Ring, and Pinky remain open. Open count = 3, very small Thumb↔Index distance. |
| **G** | Index finger and Thumb extended horizontally (sideways), remaining fingers closed. Horizontal orientation (`is_vertical = 0`). |
| **H** | Index and Middle fingers open and pointing sideways (horizontal). Both have `is_vertical = 0` and high mask overlap. |
| **I** | Only Pinky finger is open. Open count = 1, only Pinky tip-to-palm distance is large. |
| **J** | Pinky-extended hand pose captured as a static skeleton pose, distinguished by Pinky orientation angle and fingertip position. |
| **K** | Index and Middle fingers open in a "V" with Thumb raised between them. Distinct Thumb↔Index and Thumb↔Middle tip distances. |
| **L** | Thumb and Index finger open forming an "L" shape. Thumb is horizontal, Index is vertical. Large angle difference between them. |
| **M** | Three fingers (Index, Middle, Ring) folded down over the tucked thumb. Closed fist shape with distinct fingertip Y positions. |
| **N** | Two fingers (Index, Middle) folded down over the tucked thumb. Similar closed shape separated by subtle fingertip and thumb offsets. |
| **O** | All fingers curved to meet the thumb and form a closed circle. Moderate tip-to-palm distances and small Thumb↔fingertip gaps. |
| **P** | Index and Middle pointing downward, thumb out (inverted K). Downward fingertip coordinates relative to palm center. |
| **Q** | Index finger and Thumb pointing downward (inverted G). Downward fingertip coordinates relative to palm center. |
| **R** | Index and Middle fingers are **crossed** (`is_crossed = 1.0`). The knuckle-to-tip horizontal order flips. High mask overlap. |
| **S** | Closed fist with fingers curled tightly and thumb placed across the front of the fingers. Open count = 0, compact bounding box. |
| **T** | Closed fist with thumb tucked between Index and Middle fingers. Open count = 0, separated by subtle thumb and fingertip positions. |
| **U** | Index and Middle fingers are **touching** (parallel, not crossed). `is_crossed = 0.0`, high mask overlap, small tip gap. |
| **V** | Index and Middle fingers open and **spread apart** in a "V". `is_crossed = 0.0`, low mask overlap, larger Index↔Middle tip distance. |
| **W** | Index, Middle, and Ring fingers open and spread apart. Open count = 3, large pairwise distances between these three tips. |
| **X** | Index finger hooked/bent while other fingers stay closed. Intermediate Index tip-to-palm distance and distinct orientation/centroid. |
| **Y** | Thumb and Pinky open, other fingers closed. Only 2 fingers open, and they are the farthest apart (largest Thumb↔Pinky distance). |
| **Z** | Index finger extended at a pointing/angled pose captured as a static skeleton pose, distinguished by Index orientation and tip coordinates. |

### The Hardest Gestures to Tell Apart

- **R vs U vs V**: These all involve Index and Middle fingers. The 5 crossing/spread features (features 64–68) were specifically added to solve this:
  - **R**: `is_crossed = 1.0` (fingers cross over each other)
  - **U**: `is_crossed = 0.0`, high `overlap` (fingers touching side by side)
  - **V**: `is_crossed = 0.0`, low `overlap` (fingers spread apart)

- **A vs E vs M vs N vs S vs T**: All six are closed-fist / curled-finger poses (`open_fingers = 0`). The model relies on subtle differences in normalized fingertip positions, thumb offsets, and hand aspect ratios (in the 26-class test set, the only 2 errors out of 2,627 samples were `S` → `E` and `T` → `N`).

---

## 🏗️ MLP Model Architecture

The Multi-Layer Perceptron (MLP) is a type of **feedforward neural network**. Here are the full details:

```
INPUT LAYER          HIDDEN LAYERS                    OUTPUT LAYER
(68 features)        (ReLU activation)                (Softmax)

  ┌─────┐          ┌─────────┐   ┌────────┐   ┌────────┐   ┌─────────┐
  │  68  │─────────│   128   │───│   64   │───│   32   │───│   26    │
  │inputs│         │ neurons │   │neurons │   │neurons │   │ classes │
  └─────┘          └─────────┘   └────────┘   └────────┘   └─────────┘
```

### Hyperparameters Used

| Parameter | Value | What It Means |
|-----------|-------|--------------|
| `hidden_layer_sizes` | (128, 64, 32) | 3 hidden layers with 128, 64, and 32 neurons |
| `activation` | ReLU | Rectified Linear Unit — outputs max(0, x). Fast and effective. |
| `solver` | Adam | Adam optimizer — adaptive learning rate, works well for most problems. |
| `alpha` | 0.0001 | L2 regularization strength — prevents overfitting by penalizing large weights. |
| `batch_size` | 64 | Processes 64 samples at a time during training. |
| `learning_rate_init` | 0.001 | Starting learning rate for the Adam optimizer. |
| `max_iter` | 500 | Maximum 500 training epochs (passes through the data). |
| `early_stopping` | True | Stops training early if validation accuracy stops improving (prevents overfitting). |
| `validation_fraction` | 0.1 | Uses 10% of training data as validation set for early stopping. |
| `n_iter_no_change` | 20 | Stops if validation score doesn't improve for 20 consecutive epochs. |
| `random_state` | 42 | Fixed random seed for reproducible results. |

### Train/Test Split

- **80% Training** / **20% Testing** (stratified — each gesture has proportional representation in both sets)

---

## 📊 Dataset Details

| Property | Details |
|----------|---------|
| **Total gesture classes** | 26 (`A–Z`) |
| **Images per class** | ~500 each (ranges from 484 to 540) |
| **Total images** | 13,133 |
| **Image size** | 300 × 300 pixels |
| **Image type** | Color-coded hand skeleton on white background |
| **Image format** | JPEG (.jpg) |
| **Data collection method** | Collected using `data_collection.py` via webcam + MediaPipe |

### How Data Was Collected

1. Run `data_collection.py` and change the folder name in the code to the target letter (e.g., `"A"`, `"B"`, etc.).
2. Show the corresponding ASL hand sign to the webcam.
3. Press **S** to save the processed skeleton image.
4. Each saved image is a **white 300×300 image with only the color-coded hand skeleton** (no background, no skin — just colored lines and dots).

---

## 📈 Model Performance

Results recorded in `training_results.txt` on the 26-class dataset (`A–Z`):

| Metric | Value |
|--------|-------|
| **Total Samples** | 13,133 (10,506 train / 2,627 test) |
| **Epochs Trained** | 22 (early stopping enabled, best validation score: 100.00%) |
| **Final Training Loss** | 0.000308 |
| **Test Accuracy** | **99.92%** (2,625 / 2,627 correct) |
| **Macro Precision / Recall / F1** | 0.9992 / 0.9992 / 0.9992 |
| **Weighted Precision / Recall / F1** | 0.9992 / 0.9992 / 0.9992 |

- **24 out of 26 classes** achieved **1.0000** precision, recall, and F1-score on the hold-out test set.
- Only **2 misclassifications** occurred across all 2,627 test samples: 1 `S` predicted as `E`, and 1 `T` predicted as `N`.
- See `training_results.txt` for the full per-class report and `confusion_matrix.png` for the visual confusion matrix:

![MLP Confusion Matrix](confusion_matrix.png)

---

## ✏️ Auto-Correct System

The live testing app (`test_live_mlp.py`) includes a **Hybrid Auto-Correct Engine** that fixes spelling mistakes caused by sign language input errors.

### How It Works (Step by Step)

1. **Check priority vocabulary first** — If the word exactly matches one of ~800 common English words (like HELLO, THANK, PLEASE, SCHOOL, etc.), accept it immediately.
2. **Collapse repeated letters** — If you accidentally held a sign too long and got "HELLLO" or "HIII", it collapses to "HELLO" or "HI".
3. **Check English dictionary** — Uses `pyspellchecker` to verify if the word is a valid English word.
4. **Fuzzy match priority vocabulary** — Uses `difflib.get_close_matches` (sequence similarity) to find the closest word from the priority list.
5. **Full dictionary correction** — As a last resort, uses pyspellchecker's Levenshtein distance algorithm to suggest the closest real English word.

### When Does Auto-Correct Trigger?

- **Automatically** when you remove your hand from the camera (= word boundary / space).
- **When you click STOP** — corrects the last word in the sentence.

---

## 🚀 How to Run the Project

### Prerequisites

- Python 3.10 or higher
- A working webcam

### Execution Order (Which File to Run and When)

> [!IMPORTANT]
> **Do NOT run `feature_extractor.py` directly.** It is a helper module that is automatically used by `train_mlp.py` and `test_live_mlp.py`. Just make sure it is in the same folder as the other scripts.

```
 STEP 0                STEP 1                    STEP 2                    STEP 3
 (one time)            (data collection)         (training)                (live testing)
 ──────────           ────────────────           ──────────                ──────────────
 pip install          python                     python                    python
 -r requirements.txt  data_collection.py         train_mlp.py              test_live_mlp.py
                           │                         │                         │
                           │ saves images to          │ reads images from       │ loads model from
                           │ dataset/{letter}/        │ dataset/ folders        │ hand_gesture_mlp.pkl
                           │                         │                         │
                           │                         │ imports                  │ imports
                           │                         │ feature_extractor.py     │ feature_extractor.py
                           │                         │ (automatically)          │ (automatically)
                           │                         │                         │
                           ▼                         │ saves model to           ▼
                      300x300 skeleton              │ hand_gesture_mlp.pkl    Live GUI App with
                      images on white               ▼                        sentence builder
                      background                Trained model
```

### Step 0: Create Virtual Environment & Install Dependencies (One Time Only)

A **virtual environment (venv)** keeps all the project's libraries separate from your system Python. This avoids version conflicts with other projects.

**Create the virtual environment:**

```bash
python -m venv .venv
```

This creates a `.venv` folder inside your project directory containing a clean, isolated Python installation.

**Activate the virtual environment:**

| Operating System | Command |
|-----------------|---------|
| **Windows (CMD)** | `.venv\Scripts\activate` |
| **Windows (PowerShell)** | `.venv\Scripts\Activate.ps1` |
| **Linux / macOS** | `source .venv/bin/activate` |

After activation, you will see `(.venv)` at the beginning of your terminal prompt — this means you are inside the virtual environment.

> [!TIP]
> Every time you open a new terminal to work on this project, you need to **activate the venv again** using the command above. Without activation, `pip install` will install libraries globally instead of inside the project.

**Install all required libraries inside the venv:**

```bash
pip install -r requirements.txt
```

**To deactivate the virtual environment** (when you are done working):

```bash
deactivate
```

### Step 1: Collect Data (Optional — Dataset Already Included)

> [!NOTE]
> You can **skip this step** if you already have the `dataset/` folder with images. This step is only needed if you want to add new gesture data or re-collect from scratch.

```bash
python data_collection.py
```

- Change the folder name in line 28 of `data_collection.py` to your target letter (e.g., `"A"`, `"B"`, etc.).
- Show the hand sign to the webcam.
- Press **S** to save images. Press **ESC** to exit.
- Repeat for each letter you want to collect.
- `feature_extractor.py` is **NOT** needed here — this script uses its own copy of the drawing function.

### Step 2: Train the Model

```bash
python train_mlp.py
```

This script **automatically imports `feature_extractor.py`** behind the scenes (you don't need to do anything — just make sure `feature_extractor.py` is in the same folder).

What happens when you run it:
1. Loads all images from every subfolder inside `dataset/`
2. Calls `extract_hand_features()` from `feature_extractor.py` on each image → gets 68 numbers per image
3. Applies `StandardScaler` on all features
4. Trains the MLP model (128→64→32 neurons)
5. Prints accuracy and classification report
6. Saves the model to `hand_gesture_mlp.pkl`

### Step 3: Run the Live App

> [!IMPORTANT]
> You **must** run Step 2 first so that `hand_gesture_mlp.pkl` exists. Without the trained model file, this script will show an error.

```bash
python test_live_mlp.py
```

This script **automatically imports `feature_extractor.py`** behind the scenes to extract features from your live hand in real time.

This opens a **GUI window** with:
- Live webcam feed (left side)
- Skeleton preview (right side)
- Current prediction display
- Sentence builder with auto-correct
- START / STOP / CLEAR buttons

**How to use:**
1. Click **START** to begin capturing.
2. Show a hand sign — the app predicts the letter every 3 seconds and adds it to the sentence.
3. Remove your hand to add a **space** (word boundary) — the completed word gets auto-corrected.
4. Click **STOP** to pause. Click **CLEAR** to reset the sentence.

---

## 🖥️ Screenshots / UI Description

The live testing app (`test_live_mlp.py`) has this layout:

```
┌────────────────────────────────────────────────────────────────────┐
│    Live Sign Language to Sentence Builder (Auto-Correct Enabled)   │
├──────────────────────────────┬─────────────────────────────────────┤
│                              │  Extracted Skeleton (300x300)       │
│                              │  ┌─────────────────────┐           │
│    Live Webcam Feed          │  │  Color-coded hand   │           │
│    (640 x 480)               │  │  skeleton preview   │           │
│                              │  └─────────────────────┘           │
│    Hand detected with        │  Current Sign: B (94.2%)           │
│    bounding box and          │  Next Capture: 1.3s                │
│    prediction label          │  ████████░░░░░░ (progress bar)     │
│                              │  Last Added: 'B' (94%)             │
│                              │  Auto-Correct: Ready               │
├──────────────────────────────┴─────────────────────────────────────┤
│  Constructed Sentence:                                             │
│  ┌───────────────────────────────────────────────────────────────┐ │
│  │  HELLO WORLD_                                                 │ │
│  └───────────────────────────────────────────────────────────────┘ │
├────────────────────────────────────────────────────────────────────┤
│        [ ▶ START ]        [ ■ STOP ]        [ ✖ CLEAR ]           │
└────────────────────────────────────────────────────────────────────┘
```

---

## 🔮 Future Improvements

- Add number gestures (0–9)
- Add common word-level gestures (instead of spelling letter by letter)
- Use a CNN or deep learning model for higher accuracy
- Add text-to-speech (TTS) to speak the sentence out loud
- Add support for two-hand gestures

---

## 👨‍💻 Built With

- **Machine Learning Model**: MLP (Multi-Layer Perceptron) from scikit-learn
- **Hand Detection**: Google MediaPipe Hands
- **Feature Scaling**: StandardScaler (Z-score normalization)
- **Image Processing**: OpenCV (HSV segmentation, Distance Transform, PCA, Morphology)
- **GUI Framework**: Tkinter
- **Auto-Correct**: pyspellchecker + difflib + priority vocabulary
- **Language**: Python 3.12

---

*Made with ❤️ — A Sign Language Recognition Project*
