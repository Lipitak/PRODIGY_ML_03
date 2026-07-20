"""
PRODIGY_ML_03 - Cat vs Dog Classification using SVM
=====================================================
Dataset: Kaggle Dogs vs Cats (https://www.kaggle.com/c/dogs-vs-cats/data)

Pipeline:
1. Load images from train/ folder (filenames: cat.N.jpg, dog.N.jpg)
2. Extract features -> both RAW PIXELS and HOG (compare which is better)
3. Train/test split
4. Compare kernels (linear, rbf, poly) using default params
5. Tune the best kernel with GridSearchCV
6. Evaluate: accuracy, confusion matrix, classification report
7. Save the best model + scaler for later use (predict_image.py)
"""

import os
import cv2
import numpy as np
import joblib
import matplotlib.pyplot as plt
from skimage.feature import hog
from sklearn.svm import SVC
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report, ConfusionMatrixDisplay

# ----------------------------
# CONFIG
# ----------------------------
# This dataset has TWO SEPARATE FOLDERS (not filename-prefix style):
#   kagglecatsanddogs_3367a/PetImages/Cat/*.jpg
#   kagglecatsanddogs_3367a/PetImages/Dog/*.jpg
PETIMAGES_DIR = "." # path to the folder that contains Cat/ and Dog/
IMG_SIZE = 64                  # resize all images to IMG_SIZE x IMG_SIZE
SAMPLES_PER_CLASS = 1000       # subset size (25000 total is too slow for SVM) -> increase later if you want
RANDOM_STATE = 42

# ----------------------------
# STEP 1: LOAD IMAGES
# ----------------------------
def load_images(petimages_dir, samples_per_class):
    """
    Reads images from PetImages/Cat and PetImages/Dog, resizes to IMG_SIZE x IMG_SIZE,
    converts to grayscale.
    Returns: list of images (as numpy arrays), list of labels (0=cat, 1=dog)

    Note: this dataset has some corrupted/truncated image files (known issue) -
    we skip any file that fails to read instead of crashing.
    """
    images = []
    labels = []

    class_folders = {"Cat": 0, "Dog": 1}

    for folder_name, label in class_folders.items():
        folder_path = os.path.join(petimages_dir, folder_name)
        filenames = sorted(os.listdir(folder_path))

        count = 0
        for fname in filenames:
            if count >= samples_per_class:
                break

            img_path = os.path.join(folder_path, fname)
            img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
            if img is None:
                # corrupted / unreadable file - skip it
                continue

            img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
            images.append(img)
            labels.append(label)
            count += 1

        print(f"  Loaded {count} images from {folder_name}")

    return images, labels


# ----------------------------
# STEP 2: FEATURE EXTRACTION
# ----------------------------
def extract_raw_pixel_features(images):
    """Simple approach: flatten each image into a 1D vector."""
    return np.array([img.flatten() for img in images])


def extract_hog_features(images):
    """
    HOG (Histogram of Oriented Gradients) captures edges/shapes
    (e.g. ear shape, face outline) instead of raw brightness values.
    This usually helps SVM separate cats vs dogs better.
    """
    hog_features = []
    for img in images:
        feat = hog(
            img,
            orientations=9,
            pixels_per_cell=(8, 8),
            cells_per_block=(2, 2),
            block_norm="L2-Hys"
        )
        hog_features.append(feat)
    return np.array(hog_features)


# ----------------------------
# STEP 3: TRAIN + COMPARE A GIVEN FEATURE SET
# ----------------------------
def train_and_evaluate(X, y, feature_name):
    print(f"\n{'='*50}")
    print(f"Feature type: {feature_name}")
    print(f"{'='*50}")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y
    )

    # Scaling is important for SVM (distance-based algorithm)
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    # --- Compare kernels with default params ---
    kernel_results = {}
    for kernel in ["linear", "rbf", "poly"]:
        clf = SVC(kernel=kernel)
        clf.fit(X_train_scaled, y_train)
        preds = clf.predict(X_test_scaled)
        acc = accuracy_score(y_test, preds)
        kernel_results[kernel] = acc
        print(f"  Kernel={kernel:6s} -> Accuracy: {acc:.4f}")

    best_kernel = max(kernel_results, key=kernel_results.get)
    print(f"  Best kernel: {best_kernel} ({kernel_results[best_kernel]:.4f})")

    return {
        "X_train": X_train_scaled, "X_test": X_test_scaled,
        "y_train": y_train, "y_test": y_test,
        "scaler": scaler,
        "kernel_results": kernel_results,
        "best_kernel": best_kernel
    }


# ----------------------------
# STEP 4: GRIDSEARCH TUNING ON THE BEST FEATURE+KERNEL COMBO
# ----------------------------
def tune_best_model(data):
    print(f"\n{'='*50}")
    print("GridSearchCV Tuning (this may take a few minutes)")
    print(f"{'='*50}")

    param_grid = {
        "C": [0.1, 1, 10],
        "gamma": ["scale", 0.01, 0.001],
        "kernel": [data["best_kernel"]]
    }

    grid = GridSearchCV(SVC(), param_grid, cv=3, n_jobs=-1, verbose=1)
    grid.fit(data["X_train"], data["y_train"])

    print(f"Best params: {grid.best_params_}")
    print(f"Best CV accuracy: {grid.best_score_:.4f}")

    return grid.best_estimator_


# ----------------------------
# STEP 5: FINAL EVALUATION
# ----------------------------
def final_evaluation(model, data, save_prefix="final"):
    preds = model.predict(data["X_test"])
    acc = accuracy_score(data["y_test"], preds)

    print(f"\nFinal Test Accuracy: {acc:.4f}\n")
    print("Classification Report:")
    print(classification_report(data["y_test"], preds, target_names=["Cat", "Dog"]))

    cm = confusion_matrix(data["y_test"], preds)
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=["Cat", "Dog"])
    disp.plot(cmap="Blues")
    plt.title(f"Confusion Matrix - {save_prefix}")
    plt.savefig(f"{save_prefix}_confusion_matrix.png")
    print(f"Saved confusion matrix -> {save_prefix}_confusion_matrix.png")

    return acc


# ----------------------------
# MAIN
# ----------------------------
if __name__ == "__main__":
    print("Loading images...")
    images, labels = load_images(PETIMAGES_DIR, SAMPLES_PER_CLASS)
    print(f"Loaded {len(images)} images ({labels.count(0)} cats, {labels.count(1)} dogs)")

    # --- Raw pixel approach ---
    X_raw = extract_raw_pixel_features(images)
    raw_data = train_and_evaluate(X_raw, labels, "Raw Pixels")

    # --- HOG approach ---
    X_hog = extract_hog_features(images)
    hog_data = train_and_evaluate(X_hog, labels, "HOG Features")

    # --- Comparison graph: raw vs HOG across kernels ---
    kernels = list(raw_data["kernel_results"].keys())
    raw_accs = [raw_data["kernel_results"][k] for k in kernels]
    hog_accs = [hog_data["kernel_results"][k] for k in kernels]

    x = np.arange(len(kernels))
    width = 0.35
    plt.figure(figsize=(7, 5))
    plt.bar(x - width/2, raw_accs, width, label="Raw Pixels")
    plt.bar(x + width/2, hog_accs, width, label="HOG Features")
    plt.xticks(x, kernels)
    plt.ylabel("Accuracy")
    plt.title("Raw Pixels vs HOG Features (by kernel)")
    plt.legend()
    plt.savefig("feature_comparison.png")
    print("\nSaved comparison graph -> feature_comparison.png")

    # --- Pick overall best (HOG usually wins) and tune it ---
    overall_best = hog_data if max(hog_data["kernel_results"].values()) >= max(raw_data["kernel_results"].values()) else raw_data
    feature_used = "HOG" if overall_best is hog_data else "Raw Pixels"
    print(f"\nOverall best feature type: {feature_used}")

    tuned_model = tune_best_model(overall_best)
    final_evaluation(tuned_model, overall_best, save_prefix="tuned_svm")

    # --- Save model + scaler + config for the predictor script ---
    joblib.dump(tuned_model, "svm_model.pkl")
    joblib.dump(overall_best["scaler"], "scaler.pkl")
    joblib.dump({"feature_type": feature_used, "img_size": IMG_SIZE}, "model_config.pkl")
    print("\nSaved model -> svm_model.pkl, scaler.pkl, model_config.pkl")
