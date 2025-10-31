import cv2
import numpy as np

def preprocess_image(image_path):
    """
    Preprocess the fingerprint image for model prediction.
    """
    img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
    assert img is not None, "Image could not be loaded. Check the file path."
    img = cv2.resize(img, (224, 224))
    assert img.shape == (224, 224), f"Unexpected image shape: {img.shape}"
    img = img / 255.0
    img = np.stack((img,) * 3, axis=-1)
    assert img.shape == (224, 224, 3), f"Unexpected RGB shape: {img.shape}"
    img = img.reshape(1, 224, 224, 3)
    assert img.shape == (1, 224, 224, 3), f"Unexpected batch shape: {img.shape}"
    return img