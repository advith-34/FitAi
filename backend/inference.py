"""Loads trained models and runs inference on a 30-frame window. §5.3.4"""
import torch
import numpy as np
from pathlib import Path
from typing import Optional, Dict
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from ml_training.models import ExerciseCNNBiLSTM, FormCNNGRU

EXERCISES = [
    "squat", "pushup", "bicep_curl", "shoulder_press",
    "side_bend", "bent_over_row", "triceps_ext",
]
FORM_LABELS = ["bad", "good"]


class InferenceEngine:
    """Wraps both models. Gracefully degrades if weights not found."""

    def __init__(
        self,
        exercise_path: Optional[str] = None,
        form_path: Optional[str] = None,
        device: str = "cpu",
    ):
        self.device = torch.device(device)

        self.exercise_model = ExerciseCNNBiLSTM().to(self.device).eval()
        self.form_model = FormCNNGRU().to(self.device).eval()

        self.exercise_loaded = False
        self.form_loaded = False

        if exercise_path and Path(exercise_path).exists():
            self.exercise_model.load_state_dict(torch.load(exercise_path, map_location=self.device))
            self.exercise_loaded = True
            print(f"[inference] Exercise weights loaded: {exercise_path}")
        else:
            print(f"[inference] ⚠️ Exercise weights not found — using random init")

        if form_path and Path(form_path).exists():
            self.form_model.load_state_dict(torch.load(form_path, map_location=self.device))
            self.form_loaded = True
            print(f"[inference] Form weights loaded: {form_path}")
        else:
            print(f"[inference] ⚠️ Form weights not found — using random init")

    @torch.no_grad()
    def predict(self, window: np.ndarray) -> Dict:
        """Input: (30, 8) angles → dict of predictions."""
        x = torch.from_numpy(window).float().unsqueeze(0).to(self.device)  # (1, 30, 8)

        ex_logits = self.exercise_model(x)
        ex_probs = torch.softmax(ex_logits, dim=-1)[0]
        ex_idx = int(ex_probs.argmax())
        ex_conf = float(ex_probs[ex_idx])

        fm_logits = self.form_model(x)
        fm_probs = torch.softmax(fm_logits, dim=-1)[0]
        fm_idx = int(fm_probs.argmax())
        fm_conf = float(fm_probs[fm_idx])

        return {
            "exercise": EXERCISES[ex_idx],
            "exercise_confidence": round(ex_conf, 3),
            "form": FORM_LABELS[fm_idx],
            "form_confidence": round(fm_conf, 3),
        }
