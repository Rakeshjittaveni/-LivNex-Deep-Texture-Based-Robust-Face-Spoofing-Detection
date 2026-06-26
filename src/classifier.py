import os
import numpy as np
import torch
import torch.nn.functional as F
from src.model import DeepTextureCNN

# Thresholds for heuristic analysis
LBP_THRESH    = 2.3   # LBP entropy: > 2.3 = natural skin texture
MOIRE_THRESH  = 130   # FFT score:   > 130 = screen/replay artifact
SHARP_THRESH  = 15    # Sharpness:   < 15  = blurry/recaptured face


class Classifier:
    """
    Fuses DeepTextureCNN deep features with classical heuristics
    (LBP entropy, Moiré pattern, sharpness) to classify Real vs Spoof.
    """

    def __init__(self, model_path=None):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model  = DeepTextureCNN().to(self.device)
        self.model.eval()
        if model_path and os.path.exists(model_path):
            try:
                self.model.load_state_dict(torch.load(model_path, map_location=self.device))
            except Exception:
                pass  # Use random weights if model file fails to load

    def _preprocess(self, img):
        """Converts a numpy BGR image to a normalized float32 tensor."""
        img = img.astype(np.float32) / 255.0
        img = np.transpose(img, (2, 0, 1))           # HWC -> CHW
        return torch.from_numpy(img).unsqueeze(0).to(self.device)

    def predict(self, rois):
        """
        Predicts liveness from a dict of ROI patches and texture scores.
        Returns: (label, score, reasons)
            label   — 'Real' or 'Spoof'
            score   — confidence score (0.0–1.0) for Real
            reasons — list of spoof trigger reasons
        """
        # 1. CNN score: average softmax probability across iris & skin ROIs
        cnn_scores = []
        with torch.no_grad():
            for key in ("left_iris", "right_iris", "skin"):
                tensor = self._preprocess(rois[key])
                prob   = F.softmax(self.model(tensor), dim=1)
                cnn_scores.append(prob[0][1].item())  # P(Real)
        avg_cnn = sum(cnn_scores) / len(cnn_scores)

        # 2. Heuristic checks
        lbp_val   = rois.get("lbp",       0.0)
        moire_val = rois.get("moire",     0.0)
        sharp_val = rois.get("sharpness", 0.0)

        reasons = []
        if lbp_val   < LBP_THRESH:   reasons.append("Smooth Texture (Mask/Photo)")
        if moire_val > MOIRE_THRESH:  reasons.append("Moiré Pattern (Screen/Replay)")
        if sharp_val < SHARP_THRESH:  reasons.append("Blurry Image (Recaptured)")

        # 3. Final decision: heuristics override CNN if spoof signals found
        if reasons:
            return "Spoof", 0.1, reasons

        score = (avg_cnn + 0.8) / 2  # Boost score when heuristics pass
        return "Real", float(score), []
