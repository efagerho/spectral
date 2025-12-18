"""
YOLO11 Object Detection Class

This module provides a class for loading and using YOLO11 models for object detection.
"""

from pathlib import Path
from typing import Union, Optional
import torch
from PIL import Image
import cv2
from ultralytics import YOLO


class YOLODetector:
    """
    A class for loading and using YOLO11 models for object detection.

    This class loads a YOLO11 model and provides functionality to perform
    object detection on images with configurable confidence thresholds.
    """

    def __init__(self, model_path: Union[str, Path]):
        """
        Initialize the YOLO detector with a model.

        Args:
            model_path: Path to the YOLO11 model file (.pt format)
                       or model name (e.g., 'yolo11n.pt', 'yolo11s.pt', etc.)

        Raises:
            FileNotFoundError: If the model file doesn't exist
            Exception: If the model fails to load
        """
        model_path = str(model_path)
        self.model = YOLO(model_path)
        self.model_path = model_path

    def detect(
        self,
        image: Union[str, Path, torch.Tensor, Image.Image],
        confidence: float = 0.25,
        save_path: Optional[Union[str, Path]] = None,
    ) -> torch.Tensor:
        """
        Perform object detection on an image and return it with bounding boxes drawn.

        Args:
            image: Input image as file path, PyTorch tensor, or PIL Image
            confidence: Confidence threshold (0.0 to 1.0) for drawing bounding boxes.
                       Only detections above this threshold will be drawn.
            save_path: Optional path to save the result image. If None, image is not saved.

        Returns:
            torch.Tensor: Image with bounding boxes drawn (BGR format, shape: [H, W, 3])

        Raises:
            ValueError: If confidence is not between 0.0 and 1.0
            Exception: If image loading or detection fails
        """
        if not 0.0 <= confidence <= 1.0:
            raise ValueError(
                f"Confidence must be between 0.0 and 1.0, got {confidence}"
            )

        # Load image and convert to numpy array for OpenCV processing
        if isinstance(image, (str, Path)):
            img_np = cv2.imread(str(image))
            if img_np is None:
                raise ValueError(f"Could not load image from {image}")
        elif isinstance(image, Image.Image):
            # Convert PIL Image to torch tensor, then to numpy for OpenCV
            import numpy as np

            # Convert PIL to RGB numpy array
            img_rgb = np.array(image.convert("RGB"))
            # Convert RGB to BGR for OpenCV
            img_np = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR)
        elif isinstance(image, torch.Tensor):
            # Convert torch tensor to numpy array
            img_np = image.cpu().numpy()
            # Handle different tensor formats
            if len(img_np.shape) == 4:  # Batch dimension
                img_np = img_np[0]
            if len(img_np.shape) == 3:
                # Check if channels are first (C, H, W) or last (H, W, C)
                if img_np.shape[0] == 3 or img_np.shape[0] == 1:
                    img_np = img_np.transpose(1, 2, 0)
                # Normalize if values are in [0, 1]
                if img_np.max() <= 1.0:
                    img_np = (img_np * 255).astype("uint8")
                else:
                    img_np = img_np.astype("uint8")
                # Convert RGB to BGR if needed
                if img_np.shape[2] == 3:
                    img_np = cv2.cvtColor(img_np, cv2.COLOR_RGB2BGR)
        else:
            raise TypeError(f"Unsupported image type: {type(image)}")

        # Perform detection
        results = self.model(img_np, conf=confidence, verbose=False)

        # Draw bounding boxes on the image
        annotated_img_np = results[0].plot(conf=confidence)

        # Convert back to torch tensor
        annotated_img = torch.from_numpy(annotated_img_np)

        # Save if path is provided
        if save_path is not None:
            cv2.imwrite(str(save_path), annotated_img_np)

        return annotated_img

    def detect_batch(
        self,
        images: list,
        confidence: float = 0.25,
        save_dir: Optional[Union[str, Path]] = None,
    ) -> list:
        """
        Perform object detection on multiple images.

        Args:
            images: List of images (each can be path, PyTorch tensor, or PIL Image)
            confidence: Confidence threshold for drawing bounding boxes
            save_dir: Optional directory to save result images

        Returns:
            list: List of annotated images (PyTorch tensors)
        """
        results = []
        save_dir = Path(save_dir) if save_dir else None

        if save_dir:
            save_dir.mkdir(parents=True, exist_ok=True)

        for i, image in enumerate(images):
            save_path = save_dir / f"result_{i}.jpg" if save_dir else None
            annotated = self.detect(image, confidence=confidence, save_path=save_path)
            results.append(annotated)

        return results
