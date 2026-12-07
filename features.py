"""Handcrafted feature extraction (Project 1).

This mirrors the notebook's functions exactly. If you change anything here,
the Logistic Regression model will receive different features than it was
trained on, so keep it identical to the notebook.
"""
import cv2
import numpy as np
from skimage import exposure
from skimage.feature import hog, local_binary_pattern

HANDCRAFTED_IMAGE_SIZE = (64, 64)


def _resize(image_rgb):
    return cv2.resize(image_rgb, HANDCRAFTED_IMAGE_SIZE, interpolation=cv2.INTER_AREA)


def _normalize_histogram(histogram):
    histogram = histogram.astype("float32").flatten()
    return histogram / (histogram.sum() + 1e-7)


def _channel_skewness(channel):
    values = channel.astype("float32").reshape(-1)
    mean_value = values.mean()
    standard_deviation = values.std() + 1e-7
    return np.mean(((values - mean_value) / standard_deviation) ** 3)


def _hsv_histogram_features(image):
    hsv = cv2.cvtColor(image, cv2.COLOR_RGB2HSV)
    hue_hist = cv2.calcHist([hsv], [0], None, [48], [0, 180])
    sat_hist = cv2.calcHist([hsv], [1], None, [32], [0, 256])
    val_hist = cv2.calcHist([hsv], [2], None, [32], [0, 256])
    global_hist = np.concatenate([
        _normalize_histogram(hue_hist),
        _normalize_histogram(sat_hist),
        _normalize_histogram(val_hist),
    ])

    _, sat_channel, val_channel = cv2.split(hsv)
    sign_mask = ((sat_channel > 35) & (val_channel > 50)).astype("uint8") * 255
    if sign_mask.sum() > 0:
        m_hue = cv2.calcHist([hsv], [0], sign_mask, [48], [0, 180])
        m_sat = cv2.calcHist([hsv], [1], sign_mask, [32], [0, 256])
        m_val = cv2.calcHist([hsv], [2], sign_mask, [32], [0, 256])
    else:
        m_hue, m_sat, m_val = hue_hist, sat_hist, val_hist
    masked_hist = np.concatenate([
        _normalize_histogram(m_hue),
        _normalize_histogram(m_sat),
        _normalize_histogram(m_val),
    ])
    return np.concatenate([global_hist, masked_hist]).astype("float32")


def _color_moment_features(image):
    hsv = cv2.cvtColor(image, cv2.COLOR_RGB2HSV)
    lab = cv2.cvtColor(image, cv2.COLOR_RGB2LAB)
    moments = []
    for color_space in [hsv, lab]:
        for c in range(3):
            channel = color_space[:, :, c].astype("float32")
            moments.extend([channel.mean(), channel.std(), _channel_skewness(channel)])
    return np.array(moments, dtype="float32")


def _hog_features(image):
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    features = hog(gray, orientations=9, pixels_per_cell=(8, 8), cells_per_block=(2, 2),
                   block_norm="L2-Hys", transform_sqrt=True, feature_vector=True)
    return features.astype("float32")


def _lbp_features(image):
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    radius = 2
    points = 8 * radius
    lbp_image = local_binary_pattern(gray, points, radius, method="uniform")
    histogram, _ = np.histogram(lbp_image.ravel(), bins=np.arange(0, points + 3),
                                range=(0, points + 2))
    return _normalize_histogram(histogram)


def _canny_features(image):
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    edges = cv2.Canny(gray, threshold1=80, threshold2=160)
    edge_density = edges.mean() / 255.0
    grid = []
    height, width = edges.shape
    for row in range(4):
        for col in range(4):
            patch = edges[row * height // 4:(row + 1) * height // 4,
                          col * width // 4:(col + 1) * width // 4]
            grid.append(patch.mean() / 255.0)
    return np.array([edge_density] + grid, dtype="float32")


def extract_handcrafted_features(image_rgb):
    """RGB uint8 image (any size) -> 2041-length feature vector."""
    image = cv2.GaussianBlur(_resize(image_rgb), (3, 3), 0)
    return np.concatenate([
        _hsv_histogram_features(image),
        _color_moment_features(image),
        _hog_features(image),
        _lbp_features(image),
        _canny_features(image),
    ]).astype("float32")


def visualize(image_rgb):
    """Intermediate feature maps for the 'Feature Visualization' section."""
    image = _resize(image_rgb)
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    hsv = cv2.cvtColor(image, cv2.COLOR_RGB2HSV)
    mask = ((hsv[:, :, 1] > 35) & (hsv[:, :, 2] > 50)).astype("uint8") * 255
    edges = cv2.Canny(gray, 80, 160)
    _, hog_image = hog(gray, orientations=9, pixels_per_cell=(8, 8), cells_per_block=(2, 2),
                       block_norm="L2-Hys", transform_sqrt=True, visualize=True,
                       feature_vector=True)
    hog_image = exposure.rescale_intensity(hog_image, in_range=(0, 10))
    lbp_image = local_binary_pattern(gray, 16, 2, method="uniform")
    return {
        "Original (64×64)": image,
        "HSV hue": hsv[:, :, 0],
        "Sign colour mask": mask,
        "HOG (shape)": hog_image,
        "Canny edges": edges,
        "LBP (texture)": lbp_image,
    }
