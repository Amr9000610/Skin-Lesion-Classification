import cv2
import numpy as np


def preprocess_image(img_bgr, size=(256, 256)):

    # 1. Resize
    resized = cv2.resize(img_bgr, size)

    # 2. Convert to Grayscale
    gray = cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY)

    # 3. Create Structuring Element
    kernel = cv2.getStructuringElement(
        cv2.MORPH_RECT, (17, 17)
    )

    # 4. Dilation
    dilated = cv2.dilate(gray, kernel)

    # 5. Erosion
    closed = cv2.erode(dilated, kernel)

    # 6. Subtract Original Image
    blackhat = cv2.subtract(closed, gray)

    # 7. Thresholding
    _, hair_mask = cv2.threshold(
        blackhat, 10, 255, cv2.THRESH_BINARY
    )

    # 8. Inpainting
    clean_bgr = cv2.inpaint(
        resized, hair_mask, 1, cv2.INPAINT_TELEA
    )

    # 9. Grayscale
    clean_gray = cv2.cvtColor(
        clean_bgr, cv2.COLOR_BGR2GRAY
    )

    # 10. Gaussian Blur
    blurred_gray = cv2.GaussianBlur(
        clean_gray, (5, 5), 0
    )

    return clean_bgr, blurred_gray