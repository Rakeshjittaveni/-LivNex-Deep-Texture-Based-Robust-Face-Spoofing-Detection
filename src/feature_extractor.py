import cv2
import numpy as np
from skimage.feature import local_binary_pattern


class FeatureExtractor:
    """
    Extracts texture features (LBP, Moiré, Sharpness) and
    Region-of-Interest (ROI) patches from the detected face.
    """

    # MediaPipe Face Mesh landmark indices
    LEFT_IRIS  = [474, 475, 476, 477]
    RIGHT_IRIS = [469, 470, 471, 472]
    LEFT_CHEEK = [234, 93, 132, 58]
    RIGHT_CHEEK = [454, 323, 361, 288]

    LBP_RADIUS = 1
    LBP_POINTS = 8

    def __init__(self, target_size=(64, 64)):
        self.target_size = target_size

    def get_lbp_score(self, image):
        """Returns LBP entropy — higher means more natural skin texture."""
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        lbp  = local_binary_pattern(gray, self.LBP_POINTS, self.LBP_RADIUS, method="uniform")
        hist, _ = np.histogram(lbp.ravel(), bins=np.arange(0, self.LBP_POINTS + 3),
                               range=(0, self.LBP_POINTS + 2))
        hist = hist.astype("float")
        hist /= (hist.sum() + 1e-7)
        return float(-np.sum(hist * np.log2(hist + 1e-7)))

    def get_moire_score(self, image):
        """Returns FFT high-frequency energy — high value indicates screen/replay artifact."""
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        fshift = np.fft.fftshift(np.fft.fft2(gray))
        mag = 20 * np.log(np.abs(fshift) + 1e-7)
        h, w = gray.shape
        ch, cw = h // 2, w // 2
        mag[ch - 10:ch + 10, cw - 10:cw + 10] = 0  # Mask low-freq center
        return float(np.mean(mag))

    def get_sharpness(self, image):
        """Returns Laplacian variance — low value means blurry/recaptured face."""
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        return float(cv2.Laplacian(gray, cv2.CV_64F).var())

    def extract_roi(self, image, landmarks, indices):
        """Crops and resizes a facial region defined by landmark indices."""
        h, w, _ = image.shape
        points = np.array([
            [int(landmarks.landmark[i].x * w), int(landmarks.landmark[i].y * h)]
            for i in indices
        ])
        x, y, wr, hr = cv2.boundingRect(points)
        pad = 10
        x  = max(0, x - pad)
        y  = max(0, y - pad)
        wr = min(w - x, wr + 2 * pad)
        hr = min(h - y, hr + 2 * pad)
        roi = image[y:y + hr, x:x + wr]
        if roi.size == 0:
            return np.zeros((self.target_size[0], self.target_size[1], 3), dtype=np.uint8)
        return cv2.resize(roi, self.target_size)

    def get_features(self, image, landmarks):
        """Returns a dict of ROI patches and texture scores for the classifier."""
        left_iris  = self.extract_roi(image, landmarks, self.LEFT_IRIS)
        right_iris = self.extract_roi(image, landmarks, self.RIGHT_IRIS)
        skin       = self.extract_roi(image, landmarks, self.LEFT_CHEEK)
        return {
            "left_iris":  left_iris,
            "right_iris": right_iris,
            "skin":       skin,
            "lbp":        self.get_lbp_score(skin),
            "moire":      self.get_moire_score(skin),
            "sharpness":  self.get_sharpness(skin),
        }
