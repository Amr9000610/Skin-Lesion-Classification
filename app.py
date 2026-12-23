import streamlit as st
import cv2
import numpy as np
import pandas as pd
import joblib
from PIL import Image
from preprocess import preprocess_image
from detect import detect_lesion
from describe import extract_shape_features, extract_texture_features, extract_color_features

FEATURE_COLUMNS = [
    "chain_changes", "circularity", "aspect_ratio",
    "contrast", "homogeneity", "energy", "correlation", "entropy",
    "b_mean", "g_mean", "r_mean", "b_std", "g_std", "r_std",
    "h_mean", "s_mean", "v_mean", "h_std", "s_std", "v_std"
]

st.set_page_config(page_title="Skin Lesion Classifier", layout="wide")

st.title("Skin lesion classification")
st.caption("Classical computer vision pipeline: hair removal, Otsu segmentation, shape & GLCM descriptors, and XGBoost classification.")


@st.cache_resource
def load_model():
    return joblib.load("best_skin_model.pkl"), joblib.load("scaler.pkl")


try:
    model, scaler = load_model()
except Exception:
    st.error("Model files not found. Run describe.py and classify.py first.")
    st.stop()

uploaded_file = st.file_uploader("Upload a dermoscopic skin lesion image", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    image = Image.open(uploaded_file).convert("RGB")
    img_bgr = cv2.cvtColor(np.array(image), cv2.COLOR_RGB2BGR)

    clean_bgr, blurred_gray = preprocess_image(img_bgr)
    mask, contour = detect_lesion(blurred_gray)

    contour_img = clean_bgr.copy()
    if contour is not None:
        cv2.drawContours(contour_img, [contour], -1, (0, 255, 0), 2)

    st.subheader("1. Visual processing stages")
    c1, c2, c3, c4 = st.columns(4)
    c1.image(image, caption="Original image", use_container_width=True)
    c2.image(
        cv2.cvtColor(clean_bgr, cv2.COLOR_BGR2RGB),
        caption="Preprocess (hair removed)",
        use_container_width=True,
    )
    c3.image(mask, caption="Detect (Otsu + morphology)", use_container_width=True)
    c4.image(
        cv2.cvtColor(contour_img, cv2.COLOR_BGR2RGB),
        caption="Boundary contour",
        use_container_width=True,
    )

    clean_gray = cv2.cvtColor(clean_bgr, cv2.COLOR_BGR2GRAY)
    features = (
        extract_shape_features(contour)
        + extract_texture_features(clean_gray, mask)
        + extract_color_features(clean_bgr, mask)
    )
    features_df = pd.DataFrame([features], columns=FEATURE_COLUMNS)
    scaled_features = scaler.transform(features_df)
    pred = model.predict(scaled_features)[0]
    probs = model.predict_proba(scaled_features)[0]

    st.divider()
    col_feat, col_res = st.columns([3, 2], gap="large")

    with col_feat:
        st.subheader("2. Extracted descriptors")
        df_show = pd.DataFrame({
            "Group": [
                "Shape", "Shape", "Shape",
                "GLCM Texture", "GLCM Texture", "GLCM Texture", "GLCM Texture", "GLCM Texture",
            ],
            "Feature": [
                "Chain code changes", "Circularity", "Aspect ratio",
                "Contrast", "Homogeneity", "Energy", "Correlation", "Entropy",
            ],
            "Value": np.round(features[:8], 4),
        })
        st.dataframe(df_show, use_container_width=True, hide_index=True)

    with col_res:
        st.subheader("3. Classification result")
        label = "Malignant" if pred == 1 else "Benign"
        confidence = probs[pred] * 100

        if pred == 1:
            st.error(f"Predicted class: {label}")
        else:
            st.success(f"Predicted class: {label}")

        st.metric("Model confidence", f"{confidence:.2f}%")

        st.write(f"Benign probability: **{probs[0] * 100:.2f}%**")
        st.progress(float(probs[0]))

        st.write(f"Malignant probability: **{probs[1] * 100:.2f}%**")
        st.progress(float(probs[1]))

        st.caption("For academic demonstration only — not intended for clinical diagnosis.")
