import os
import glob
import cv2
import joblib
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

from feature_extractor import extract_hand_features

# Path to your dataset folder containing the 13 alphabet subfolders
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
DATASET_DIR = os.path.join(SCRIPT_DIR, "dataset")
MODEL_SAVE_PATH = os.path.join(SCRIPT_DIR, "hand_gesture_mlp.pkl")


def load_dataset(dataset_dir):
    X = []
    y = []

    if not os.path.exists(dataset_dir):
        raise FileNotFoundError(
            f"Dataset folder not found at: {dataset_dir}\n"
            "Please make sure your 'dataset' folder with the 13 alphabet subfolders "
            "is in the same directory as train_mlp.py."
        )

    # Sort class folders alphabetically (e.g., A, B, C, ...)
    classes = sorted([
        d for d in os.listdir(dataset_dir)
        if os.path.isdir(os.path.join(dataset_dir, d))
    ])

    if not classes:
        raise ValueError(f"No gesture subfolders found inside {dataset_dir}")

    print(f"[INFO] Found {len(classes)} gesture classes: {classes}")

    total_loaded = 0
    total_skipped = 0

    for label in classes:
        class_dir = os.path.join(dataset_dir, label)
        image_files = []
        for ext in ("*.jpg", "*.jpeg", "*.png", "*.bmp"):
            image_files.extend(glob.glob(os.path.join(class_dir, ext)))

        print(f"  -> Extracting features from '{label}' ({len(image_files)} images)...")

        for img_path in image_files:
            img = cv2.imread(img_path)
            if img is None:
                total_skipped += 1
                continue

            features = extract_hand_features(img)
            if features is None:
                total_skipped += 1
                continue

            X.append(features)
            y.append(label)
            total_loaded += 1

    print(f"\n[INFO] Successfully extracted features from {total_loaded} images "
          f"(skipped {total_skipped} invalid/blank images).")
    return np.array(X, dtype=np.float32), np.array(y)


def main():
    print("=" * 60)
    print("  STEP 1: LOADING COLOR-CODED SKELETON DATASET & FEATURES")
    print("=" * 60)
    X, y = load_dataset(DATASET_DIR)

    # Encode alphabet labels (e.g. 'A' -> 0, 'B' -> 1, ...)
    label_encoder = LabelEncoder()
    y_encoded = label_encoder.fit_transform(y)
    class_names = list(label_encoder.classes_)

    print(f"[INFO] Feature vector shape per image: {X.shape[1]} features")
    print(f"[INFO] Total samples: {X.shape[0]} across {len(class_names)} classes")

    # Split into 80% Training and 20% Testing (stratified across all 13 gestures)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y_encoded,
        test_size=0.20,
        random_state=42,
        stratify=y_encoded
    )

    # Standardize features (zero mean, unit variance) for optimal MLP convergence
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    print("\n" + "=" * 60)
    print("  STEP 2: TRAINING MULTI-LAYER PERCEPTRON (MLP) CLASSIFIER")
    print("=" * 60)
    mlp = MLPClassifier(
        hidden_layer_sizes=(128, 64, 32),
        activation="relu",
        solver="adam",
        alpha=1e-4,
        batch_size=64,
        learning_rate_init=0.001,
        max_iter=500,
        early_stopping=True,
        validation_fraction=0.1,
        n_iter_no_change=20,
        random_state=42,
        verbose=True
    )

    mlp.fit(X_train_scaled, y_train)

    print("\n" + "=" * 60)
    print("  STEP 3: EVALUATING MODEL ON TEST SET (20% HOLD-OUT)")
    print("=" * 60)
    y_pred = mlp.predict(X_test_scaled)
    acc = accuracy_score(y_test, y_pred)
    print(f"\n>>> Test Accuracy: {acc * 100:.2f}% <<<\n")

    print("Classification Report per Alphabet Gesture:")
    print(classification_report(y_test, y_pred, target_names=class_names))

    print("Confusion Matrix:")
    print(confusion_matrix(y_test, y_pred))

    # Save trained MLP model, feature scaler, and class names in one bundle
    model_bundle = {
        "model": mlp,
        "scaler": scaler,
        "classes": class_names
    }
    joblib.dump(model_bundle, MODEL_SAVE_PATH)
    print(f"\n[SUCCESS] Saved trained MLP model to: {MODEL_SAVE_PATH}")
    print("You can now run 'python test_live_mlp.py' to test live on your webcam!")


if __name__ == "__main__":
    main()