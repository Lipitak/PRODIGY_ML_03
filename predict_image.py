"""
Single Image Predictor - Cat vs Dog
Usage: python predict_image.py path/to/image.jpg
"""

import sys
import cv2
import joblib
import numpy as np
from skimage.feature import hog

def load_artifacts():
    model = joblib.load("svm_model.pkl")
    scaler = joblib.load("scaler.pkl")
    config = joblib.load("model_config.pkl")
    return model, scaler, config

def extract_features(img, feature_type):
    if feature_type == "HOG":
        return hog(
            img, orientations=9, pixels_per_cell=(8, 8),
            cells_per_block=(2, 2), block_norm="L2-Hys"
        )
    return img.flatten()

def predict(image_path):
    model, scaler, config = load_artifacts()
    img_size = config["img_size"]
    feature_type = config["feature_type"]

    img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        print(f"Could not read image: {image_path}")
        return

    img = cv2.resize(img, (img_size, img_size))
    features = extract_features(img, feature_type).reshape(1, -1)
    features_scaled = scaler.transform(features)

    pred = model.predict(features_scaled)[0]
    label = "Dog" if pred == 1 else "Cat"

    # confidence via decision_function distance (SVM doesn't give probability by default)
    confidence = abs(model.decision_function(features_scaled)[0])

    print(f"\nImage: {image_path}")
    print(f"Prediction: {label}")
    print(f"Confidence score (distance from boundary): {confidence:.2f}")

if __name__ == "__main__":
    if len(sys.argv) != 2:
        print("Usage: python predict_image.py <image_path>")
        sys.exit(1)
    predict(sys.argv[1])