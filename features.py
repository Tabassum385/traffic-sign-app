import cv2
import numpy as np
from skimage.feature import hog, local_binary_pattern, graycomatrix, graycoprops
from skimage import exposure

HANDCRAFTED_IMAGE_SIZE = (64, 64)
# ============================================================
# 9. Handcrafted feature extraction
# ============================================================

def load_rgb_image_for_features(image_path, image_size=HANDCRAFTED_IMAGE_SIZE):
    image = cv2.imread(str(image_path))
    if image is None:
        raise ValueError(f"Could not read image: {image_path}")
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    image = cv2.resize(image, image_size, interpolation=cv2.INTER_AREA)
    return image


def normalize_histogram(histogram):
    histogram = histogram.astype("float32").flatten()
    return histogram / (histogram.sum() + 1e-7)


def calculate_channel_skewness(channel):
    values = channel.astype("float32").reshape(-1)
    mean_value = values.mean()
    standard_deviation = values.std() + 1e-7
    return np.mean(((values - mean_value) / standard_deviation) ** 3)


def extract_hsv_histogram_features(image):
    hsv_image = cv2.cvtColor(image, cv2.COLOR_RGB2HSV)
    hue_histogram = cv2.calcHist([hsv_image], [0], None, [48], [0, 180])
    saturation_histogram = cv2.calcHist([hsv_image], [1], None, [32], [0, 256])
    value_histogram = cv2.calcHist([hsv_image], [2], None, [32], [0, 256])
    global_histogram = np.concatenate([
        normalize_histogram(hue_histogram),
        normalize_histogram(saturation_histogram),
        normalize_histogram(value_histogram)
    ])

    hue_channel, saturation_channel, value_channel = cv2.split(hsv_image)
    sign_mask = ((saturation_channel > 35) & (value_channel > 50)).astype("uint8") * 255

    if sign_mask.sum() > 0:
        masked_hue_histogram = cv2.calcHist([hsv_image], [0], sign_mask, [48], [0, 180])
        masked_saturation_histogram = cv2.calcHist([hsv_image], [1], sign_mask, [32], [0, 256])
        masked_value_histogram = cv2.calcHist([hsv_image], [2], sign_mask, [32], [0, 256])
    else:
        masked_hue_histogram = hue_histogram
        masked_saturation_histogram = saturation_histogram
        masked_value_histogram = value_histogram

    masked_histogram = np.concatenate([
        normalize_histogram(masked_hue_histogram),
        normalize_histogram(masked_saturation_histogram),
        normalize_histogram(masked_value_histogram)
    ])
    return np.concatenate([global_histogram, masked_histogram]).astype("float32")


def extract_color_moment_features(image):
    hsv_image = cv2.cvtColor(image, cv2.COLOR_RGB2HSV)
    lab_image = cv2.cvtColor(image, cv2.COLOR_RGB2LAB)
    moments = []
    for color_space_image in [hsv_image, lab_image]:
        for channel_index in range(3):
            channel = color_space_image[:, :, channel_index].astype("float32")
            moments.extend([channel.mean(), channel.std(), calculate_channel_skewness(channel)])
    return np.array(moments, dtype="float32")


def extract_hog_features(image):
    grayscale_image = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    features = hog(grayscale_image, orientations=9, pixels_per_cell=(8, 8), cells_per_block=(2, 2),
                   block_norm="L2-Hys", transform_sqrt=True, feature_vector=True)
    return features.astype("float32")


def extract_lbp_features(image):
    grayscale_image = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    radius = 2
    points = 8 * radius
    lbp_image = local_binary_pattern(grayscale_image, points, radius, method="uniform")
    histogram, _ = np.histogram(lbp_image.ravel(), bins=np.arange(0, points + 3), range=(0, points + 2))
    return normalize_histogram(histogram)


def extract_canny_edge_features(image):
    grayscale_image = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    edge_image = cv2.Canny(grayscale_image, threshold1=80, threshold2=160)
    edge_density = edge_image.mean() / 255.0
    grid_features = []
    height, width = edge_image.shape
    for row in range(4):
        for column in range(4):
            patch = edge_image[row * height // 4:(row + 1) * height // 4,
                               column * width // 4:(column + 1) * width // 4]
            grid_features.append(patch.mean() / 255.0)
    return np.array([edge_density] + grid_features, dtype="float32")


def extract_handcrafted_features(image_path):
    image = load_rgb_image_for_features(image_path)
    image = cv2.GaussianBlur(image, (3, 3), 0)
    feature_vector = np.concatenate([
        extract_hsv_histogram_features(image),
        extract_color_moment_features(image),
        extract_hog_features(image),
        extract_lbp_features(image),
        extract_canny_edge_features(image)
    ])
    return feature_vector.astype("float32")
