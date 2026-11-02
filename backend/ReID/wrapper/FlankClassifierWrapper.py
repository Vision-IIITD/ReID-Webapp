import os
from pathlib import Path
from typing import List, Optional, Tuple

import torch
import torch.nn as nn
from PIL import Image
from torchvision import models, transforms

from Common.shared_utils import logger

# ImageFolder sorts class directories alphabetically (left_flank, right_flank),
# so index 0 is left and index 1 is right. Confirmed against the training script.
CLASS_NAMES = ["left", "right"]

DEFAULT_WEIGHTS_PATH = (
    Path(__file__).resolve().parent.parent / "model_files" / "pth" / "tiger_flank_classifier.pth"
)


class FlankClassifierWrapper:
    """
    ResNet18 binary classifier predicting left/right flank for a tiger crop.

    Trained on WII Tiger ReID data - it is species specific and should only be
    run on tiger sessions.
    """

    def __init__(self, weights_path: str = None, device=None):
        self.weights_path = Path(weights_path) if weights_path else DEFAULT_WEIGHTS_PATH
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = None
        self.transform = None

        self._load_model()

    def _load_model(self):
        """Load the ResNet18 flank classifier and set up image transformations"""
        logger.info(f"Loading flank classifier from {self.weights_path} on {self.device}")

        if not self.weights_path.exists():
            logger.error(f"Flank classifier weights not found: {self.weights_path}")
            raise FileNotFoundError(f"Flank classifier weights not found: {self.weights_path}")

        try:
            model = models.resnet18(pretrained=False)
            num_ftrs = model.fc.in_features
            model.fc = nn.Linear(num_ftrs, len(CLASS_NAMES))

            state_dict = torch.load(self.weights_path, map_location=self.device)
            model.load_state_dict(state_dict)

            self.model = model.to(self.device)
            self.model.eval()

            # Must match the val/inference transform used during training
            self.transform = transforms.Compose([
                transforms.Resize((224, 224)),
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                     std=[0.229, 0.224, 0.225])
            ])

            logger.info("Flank classifier loaded successfully. Input size: 224x224")

        except Exception as e:
            logger.error(f"Error loading flank classifier: {e}")
            self.model = None
            raise

    def preprocess_image(self, image_path: str) -> Optional[torch.Tensor]:
        """
        Preprocess a single image. Returns None on failure so the caller can
        leave that crop unclassified rather than scoring a blank tensor.
        """
        try:
            image = Image.open(image_path).convert("RGB")
            return self.transform(image)
        except Exception as e:
            logger.error(f"Error preprocessing image {image_path}: {str(e)}")
            return None

    def classify(self, image_paths: List[str], batch_size: int = 32
                 ) -> List[Tuple[Optional[str], Optional[float]]]:
        """
        Classify flank for a list of image paths using batch processing.

        Returns a list aligned with image_paths, each entry either
        (label, confidence) or (None, None) when the image could not be read.
        """
        if self.model is None:
            logger.error("Flank classifier not available")
            raise RuntimeError("Flank classifier failed to load")

        self.model.eval()
        results: List[Tuple[Optional[str], Optional[float]]] = [(None, None)] * len(image_paths)

        for start in range(0, len(image_paths), batch_size):
            chunk = image_paths[start:start + batch_size]

            # Keep track of which originals survived preprocessing so failed
            # reads stay unclassified instead of shifting the alignment.
            tensors = []
            positions = []
            for offset, path in enumerate(chunk):
                tensor = self.preprocess_image(path)
                if tensor is not None:
                    tensors.append(tensor)
                    positions.append(start + offset)

            if not tensors:
                continue

            batch = torch.stack(tensors).to(self.device)

            with torch.no_grad():
                outputs = self.model(batch)
                probs = torch.softmax(outputs, dim=1)
                confidences, preds = torch.max(probs, dim=1)

            preds = preds.cpu().tolist()
            confidences = confidences.cpu().tolist()

            for position, pred, confidence in zip(positions, preds, confidences):
                results[position] = (CLASS_NAMES[pred], float(confidence))

        classified = sum(1 for label, _ in results if label is not None)
        logger.info(f"Flank classification complete: {classified}/{len(image_paths)} crops classified")

        return results
