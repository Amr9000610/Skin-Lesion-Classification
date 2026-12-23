import os
import cv2
import numpy as np
import pandas as pd
from skimage.feature import graycomatrix, graycoprops
from preprocess import preprocess_image
from detect import detect_lesion


def extract_shape_features(contour):
    if contour is None or len(contour) < 5:
        return [0.0, 0.0, 0.0]

    directions_map = {
        (1, 0): 0, (1, -1): 1, (0, -1): 2, (-1, -1): 3,
        (-1, 0): 4, (-1, 1): 5, (0, 1): 6, (1, 1): 7
    }

    pts = contour.reshape(-1, 2)
    chain_code = []
    for i in range(len(pts)):
        p1 = pts[i]
        p2 = pts[(i + 1) % len(pts)]
        dx = np.sign(p2[0] - p1[0])
        dy = np.sign(p2[1] - p1[1])
        if (dx, dy) in directions_map:
            chain_code.append(directions_map[(dx, dy)])

    if len(chain_code) < 2:
        return [0.0, 0.0, 0.0]

    chain_code = np.array(chain_code)
    direction_changes = np.sum(np.diff(chain_code) != 0) / len(chain_code)

    area = cv2.contourArea(contour)
    perimeter = cv2.arcLength(contour, True)
    circularity = (4 * np.pi * area) / (perimeter ** 2) if perimeter > 0 else 0.0

    x, y, w, h = cv2.boundingRect(contour)
    aspect_ratio = float(w) / h if h > 0 else 0.0

    return [direction_changes, circularity, aspect_ratio]


def extract_texture_features(clean_gray, mask):
    masked_gray = cv2.bitwise_and(clean_gray, clean_gray, mask=mask)
    quantized = (masked_gray // 32).astype(np.uint8)

    angles = [0, np.pi / 4, np.pi / 2, 3 * np.pi / 4]
    glcm = graycomatrix(quantized, distances=[1], angles=angles, levels=8, symmetric=True, normed=True)

    contrast = np.mean(graycoprops(glcm, 'contrast'))
    homogeneity = np.mean(graycoprops(glcm, 'homogeneity'))
    energy = np.mean(graycoprops(glcm, 'energy'))
    correlation = np.mean(graycoprops(glcm, 'correlation'))

    glcm_mean = np.mean(glcm, axis=(2, 3))
    glcm_nonzero = glcm_mean[glcm_mean > 0]
    entropy = -np.sum(glcm_nonzero * np.log2(glcm_nonzero))

    return [contrast, homogeneity, energy, correlation, entropy]


def extract_color_features(clean_bgr, mask):
    if np.count_nonzero(mask) == 0:
        return [0.0] * 12

    img_hsv = cv2.cvtColor(clean_bgr, cv2.COLOR_BGR2HSV)
    bgr_mean, bgr_std = cv2.meanStdDev(clean_bgr, mask=mask)
    hsv_mean, hsv_std = cv2.meanStdDev(img_hsv, mask=mask)

    return np.concatenate([
        bgr_mean.flatten(), bgr_std.flatten(),
        hsv_mean.flatten(), hsv_std.flatten()
    ]).tolist()


def extract_all_features(img_bgr):
    clean_bgr, blurred_gray = preprocess_image(img_bgr)
    mask, contour = detect_lesion(blurred_gray)
    clean_gray = cv2.cvtColor(clean_bgr, cv2.COLOR_BGR2GRAY)

    shape_feats = extract_shape_features(contour)
    texture_feats = extract_texture_features(clean_gray, mask)
    color_feats = extract_color_features(clean_bgr, mask)

    return shape_feats + texture_feats + color_feats


def build_dataset_csv(folder_path, output_csv):
    rows = []
    classes = {'benign': 0, 'malignant': 1}
    columns = [
        'chain_changes', 'circularity', 'aspect_ratio',
        'contrast', 'homogeneity', 'energy', 'correlation', 'entropy',
        'b_mean', 'g_mean', 'r_mean', 'b_std', 'g_std', 'r_std',
        'h_mean', 's_mean', 'v_mean', 'h_std', 's_std', 'v_std', 'label'
    ]

    for class_name, label in classes.items():
        class_dir = os.path.join(folder_path, class_name)
        if not os.path.exists(class_dir):
            continue
        files = os.listdir(class_dir)
        print(f"Extracting {class_name} ({len(files)} images)...")
        for f in files:
            img = cv2.imread(os.path.join(class_dir, f))
            if img is not None:
                feats = extract_all_features(img)
                rows.append(feats + [label])

    df = pd.DataFrame(rows, columns=columns)
    df.to_csv(output_csv, index=False)
    print(f"Saved {output_csv} successfully!")


if __name__ == "__main__":
    build_dataset_csv("data/train", "train_features.csv")
    build_dataset_csv("data/test", "test_features.csv")