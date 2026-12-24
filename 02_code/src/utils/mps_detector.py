"""Keep Detectorv2 crop geometry consistent with CPU and CUDA on Metal."""

from __future__ import annotations

# Load Py-Feat before torch so its macOS OpenMP initialization runs first.
from feat import Detectorv2
import torch


class MPSDetector(Detectorv2):
    """Run the three networks on Metal and use CPU reflection padding."""

    def detect_faces(self, images, face_detection_threshold=0.5):
        # In Py-Feat 2.0.3 this attribute controls the crop's grid_sample.
        # Its MPS path replicates edge pixels instead of reflecting them.
        # RetinaFace independently owns its MPS device. Each worker has a
        # private detector, and forward() transfers the crops back to Metal.
        inference_device = self.device
        try:
            self.device = torch.device("cpu")
            return super().detect_faces(images, face_detection_threshold)
        finally:
            self.device = inference_device
