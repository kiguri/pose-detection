"""
Subject Detection Service using YOLOv8 and MediaPipe.

Detects people, faces, and objects in images and returns bounding boxes
with optional keypoints for pose/face landmarks.

Improvements:
- Multi-person detection for group photos
- Smart padding based on detection type
- Better headroom for portraits
- Improved AUTO mode
"""

import logging
from typing import Optional, List
import numpy as np
from ultralytics import YOLO

# MediaPipe Tasks API (new API since 0.10.20+)
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision as mp_vision

from app.models.schemas import (
    BoundingBox, 
    DetectionResult, 
    FitMode, 
    Keypoint
)
from app.config import get_settings

logger = logging.getLogger(__name__)


class SubjectDetector:
    """
    Detects subjects in images using YOLOv8 for object detection
    and MediaPipe for pose/face landmarks.
    """
    
    # YOLO class IDs
    PERSON_CLASS_ID = 0
    
    # Padding multipliers for different detection types
    PADDING_CONFIG = {
        "face": {"top": 0.8, "bottom": 0.5, "left": 0.4, "right": 0.4},
        "upper_body": {"top": 0.3, "bottom": 0.2, "left": 0.2, "right": 0.2},
        "person": {"top": 0.15, "bottom": 0.1, "left": 0.15, "right": 0.15},
        "group": {"top": 0.1, "bottom": 0.1, "left": 0.1, "right": 0.1},
        "object": {"top": 0.1, "bottom": 0.1, "left": 0.1, "right": 0.1},
    }
    
    def __init__(self):
        self._yolo: Optional[YOLO] = None
        self._pose_landmarker: Optional[mp_vision.PoseLandmarker] = None
        self._face_detector: Optional[mp_vision.FaceDetector] = None
        self._models_loaded = False
    
    def load_models(self) -> None:
        """Load all ML models. Called once at startup."""
        settings = get_settings()
        
        logger.info(f"Loading YOLO model: {settings.yolo_model}")
        self._yolo = YOLO(settings.yolo_model)
        
        # MediaPipe Tasks API - Pose Landmarker (FULL model for better accuracy)
        logger.info("Loading MediaPipe Pose Landmarker (Full)")
        try:
            pose_options = mp_vision.PoseLandmarkerOptions(
                base_options=mp_python.BaseOptions(
                    model_asset_path=self._get_model_path("pose_landmarker_full.task")
                ),
                running_mode=mp_vision.RunningMode.IMAGE,
                num_poses=10,  # Detect up to 10 people
                min_pose_detection_confidence=0.5,
                min_tracking_confidence=0.5
            )
            self._pose_landmarker = mp_vision.PoseLandmarker.create_from_options(pose_options)
        except Exception as e:
            logger.warning(f"Could not load Pose Landmarker: {e}. Pose detection will be disabled.")
            self._pose_landmarker = None
        
        # MediaPipe Tasks API - Face Detector
        logger.info("Loading MediaPipe Face Detector")
        try:
            face_options = mp_vision.FaceDetectorOptions(
                base_options=mp_python.BaseOptions(
                    model_asset_path=self._get_model_path("blaze_face_short_range.tflite")
                ),
                running_mode=mp_vision.RunningMode.IMAGE,
                min_detection_confidence=0.5
            )
            self._face_detector = mp_vision.FaceDetector.create_from_options(face_options)
        except Exception as e:
            logger.warning(f"Could not load Face Detector: {e}. Face detection will be disabled.")
            self._face_detector = None
        
        self._models_loaded = True
        logger.info("All available models loaded successfully")
    
    def _get_model_path(self, model_name: str) -> str:
        """Get path to MediaPipe model file, downloading if needed."""
        import os
        import urllib.request
        
        models_dir = os.path.join(os.path.dirname(__file__), "..", "..", "models")
        os.makedirs(models_dir, exist_ok=True)
        model_path = os.path.join(models_dir, model_name)
        
        if not os.path.exists(model_path):
            logger.info(f"Downloading MediaPipe model: {model_name}")
            base_url = "https://storage.googleapis.com/mediapipe-models"
            
            if "pose_landmarker_full" in model_name:
                url = f"{base_url}/pose_landmarker/pose_landmarker_full/float16/1/pose_landmarker_full.task"
            elif "pose" in model_name:
                url = f"{base_url}/pose_landmarker/pose_landmarker_lite/float16/1/pose_landmarker_lite.task"
            elif "face" in model_name or "blaze" in model_name:
                url = f"{base_url}/face_detector/blaze_face_short_range/float16/1/blaze_face_short_range.tflite"
            else:
                raise ValueError(f"Unknown model: {model_name}")
            
            urllib.request.urlretrieve(url, model_path)
            logger.info(f"Downloaded {model_name}")
        
        return model_path
    
    @property
    def models_loaded(self) -> bool:
        return self._models_loaded
    
    def detect(
        self, 
        image: np.ndarray, 
        mode: FitMode = FitMode.AUTO
    ) -> Optional[DetectionResult]:
        """
        Detect subject in image based on the specified mode.
        
        Args:
            image: RGB numpy array (H, W, C)
            mode: Detection mode (FULL_BODY, UPPER_BODY, FACE, AUTO)
            
        Returns:
            DetectionResult or None if no subject found
        """
        if not self._models_loaded:
            raise RuntimeError("Models not loaded. Call load_models() first.")
        
        h, w = image.shape[:2]
        
        # Mode-specific detection
        if mode == FitMode.FACE:
            result = self._detect_all_faces(image)
            if result:
                # For face mode, face IS the priority region
                result.priority_region = result.bounding_box
                return self._apply_smart_padding(result, w, h)
            return None
        elif mode == FitMode.UPPER_BODY:
            result = self._detect_upper_body(image)
            if result:
                # Try to find face as priority region
                faces = self._get_all_face_boxes(image)
                if faces:
                    result.priority_region = faces[0]
                return self._apply_smart_padding(result, w, h)
            # Fallback to face
            result = self._detect_all_faces(image)
            if result:
                result.priority_region = result.bounding_box
                return self._apply_smart_padding(result, w, h)
            return None
        elif mode == FitMode.FULL_BODY:
            result = self._detect_all_persons(image)
            if result:
                # Try to find face as priority region
                faces = self._get_all_face_boxes(image)
                if faces:
                    result.priority_region = self._merge_bounding_boxes(faces) if len(faces) > 1 else faces[0]
                return self._apply_smart_padding(result, w, h)
            # Fallback to largest object
            return self._detect_largest_object(image)
        else:  # AUTO mode
            return self._detect_auto(image)
    
    def _detect_auto(self, image: np.ndarray) -> Optional[DetectionResult]:
        """
        Smart AUTO mode that analyzes the image to choose best detection strategy.
        
        Logic:
        1. Detect all persons first
        2. If multiple persons -> group photo, merge all bounding boxes
        3. If single person -> check if face is prominent (portrait) or not (full body)
        4. Fallback to largest object
        
        Always tries to detect a face as priority_region for smart cropping.
        """
        h, w = image.shape[:2]
        
        # Always try to detect faces for priority_region
        all_faces = self._get_all_face_boxes(image)
        priority_face = self._merge_bounding_boxes(all_faces) if all_faces else None
        
        # Step 1: Detect all persons
        person_boxes = self._get_all_person_boxes(image)
        
        if len(person_boxes) == 0:
            # No persons - try face detection
            if priority_face:
                result = DetectionResult(
                    type="face",
                    confidence=0.9,
                    bounding_box=priority_face,
                    priority_region=priority_face  # Face IS the priority
                )
                return self._apply_smart_padding(result, w, h)
            # Last resort: largest object
            return self._detect_largest_object(image)
        
        if len(person_boxes) >= 2:
            # Multiple persons - GROUP photo
            merged_bbox = self._merge_bounding_boxes(person_boxes)
            result = DetectionResult(
                type="group",
                confidence=0.9,
                bounding_box=merged_bbox,
                priority_region=priority_face  # Face center of group
            )
            return self._apply_smart_padding(result, w, h)
        
        # Single person - analyze what type of shot
        person_bbox = person_boxes[0]
        person_area = person_bbox.width * person_bbox.height
        image_area = w * h
        person_ratio = person_area / image_area
        
        if all_faces and len(all_faces) > 0:
            face_bbox = all_faces[0]
            face_area = face_bbox.width * face_bbox.height
            face_to_person = face_area / person_area if person_area > 0 else 0
            
            # If face takes up significant portion of person bbox -> portrait/bust shot
            if face_to_person > 0.15 or person_ratio < 0.3:
                # Portrait or bust shot - use upper body detection
                upper_result = self._detect_upper_body(image)
                if upper_result:
                    # Add face as priority region
                    upper_result.priority_region = face_bbox
                    return self._apply_smart_padding(upper_result, w, h)
                # Fallback to face
                result = DetectionResult(
                    type="face",
                    confidence=0.9,
                    bounding_box=face_bbox,
                    priority_region=face_bbox
                )
                return self._apply_smart_padding(result, w, h)
        
        # Full body shot or scenic photo with person
        result = DetectionResult(
            type="person",
            confidence=0.9,
            bounding_box=person_bbox,
            priority_region=priority_face  # Face as priority for full body too
        )
        return self._apply_smart_padding(result, w, h)
    
    def _get_all_person_boxes(self, image: np.ndarray) -> List[BoundingBox]:
        """Get bounding boxes for all detected persons."""
        settings = get_settings()
        results = self._yolo(image, verbose=False)[0]
        
        person_boxes = []
        for box in results.boxes:
            if int(box.cls) == self.PERSON_CLASS_ID:
                conf = float(box.conf)
                if conf >= settings.confidence_threshold:
                    x1, y1, x2, y2 = box.xyxy[0].tolist()
                    person_boxes.append(BoundingBox(
                        x=x1, y=y1,
                        width=x2 - x1,
                        height=y2 - y1
                    ))
        
        return person_boxes
    
    def _get_all_face_boxes(self, image: np.ndarray) -> List[BoundingBox]:
        """Get bounding boxes for all detected faces."""
        if self._face_detector is None:
            return []
        
        try:
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=image)
            results = self._face_detector.detect(mp_image)
            
            if not results.detections:
                return []
            
            face_boxes = []
            for detection in results.detections:
                bbox_data = detection.bounding_box
                face_boxes.append(BoundingBox(
                    x=bbox_data.origin_x,
                    y=bbox_data.origin_y,
                    width=bbox_data.width,
                    height=bbox_data.height
                ))
            
            return face_boxes
        except Exception as e:
            logger.warning(f"Face detection failed: {e}")
            return []
    
    def _merge_bounding_boxes(self, boxes: List[BoundingBox]) -> BoundingBox:
        """Merge multiple bounding boxes into one that contains all."""
        if not boxes:
            return None
        
        min_x = min(box.x for box in boxes)
        min_y = min(box.y for box in boxes)
        max_x = max(box.x + box.width for box in boxes)
        max_y = max(box.y + box.height for box in boxes)
        
        return BoundingBox(
            x=min_x,
            y=min_y,
            width=max_x - min_x,
            height=max_y - min_y
        )
    
    def _detect_all_persons(self, image: np.ndarray) -> Optional[DetectionResult]:
        """Detect all persons and return merged bounding box."""
        person_boxes = self._get_all_person_boxes(image)
        
        if not person_boxes:
            return None
        
        merged_bbox = self._merge_bounding_boxes(person_boxes)
        detection_type = "group" if len(person_boxes) >= 2 else "person"
        
        return DetectionResult(
            type=detection_type,
            confidence=0.9,
            bounding_box=merged_bbox
        )
    
    def _detect_all_faces(self, image: np.ndarray) -> Optional[DetectionResult]:
        """Detect all faces and return merged bounding box."""
        face_boxes = self._get_all_face_boxes(image)
        
        if not face_boxes:
            return None
        
        merged_bbox = self._merge_bounding_boxes(face_boxes)
        detection_type = "group" if len(face_boxes) >= 2 else "face"
        
        return DetectionResult(
            type=detection_type,
            confidence=0.9,
            bounding_box=merged_bbox
        )
    
    def _detect_upper_body(self, image: np.ndarray) -> Optional[DetectionResult]:
        """Detect upper body using MediaPipe Pose Landmarker"""
        if self._pose_landmarker is None:
            return None
        
        try:
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=image)
            results = self._pose_landmarker.detect(mp_image)
            
            if not results.pose_landmarks or len(results.pose_landmarks) == 0:
                return None
            
            h, w = image.shape[:2]
            
            # Collect keypoints from ALL detected poses
            all_keypoints = []
            all_xs, all_ys = [], []
            
            for pose_landmarks in results.pose_landmarks:
                # Upper body landmarks: head, shoulders, elbows, wrists, hips
                upper_body_indices = [0, 11, 12, 13, 14, 15, 16, 23, 24]
                landmark_names = ["nose", "left_shoulder", "right_shoulder", "left_elbow", 
                                  "right_elbow", "left_wrist", "right_wrist", "left_hip", "right_hip"]
                
                for idx, name in zip(upper_body_indices, landmark_names):
                    if idx < len(pose_landmarks):
                        lm = pose_landmarks[idx]
                        if lm.visibility > 0.3:  # Lower threshold to catch more points
                            px, py = lm.x * w, lm.y * h
                            all_xs.append(px)
                            all_ys.append(py)
                            all_keypoints.append(Keypoint(
                                name=name,
                                x=px,
                                y=py,
                                confidence=lm.visibility
                            ))
            
            if len(all_xs) < 3:
                return None
            
            # Calculate bounding box from all keypoints
            min_x, max_x = min(all_xs), max(all_xs)
            min_y, max_y = min(all_ys), max(all_ys)
            
            bbox = BoundingBox(
                x=min_x,
                y=min_y,
                width=max_x - min_x,
                height=max_y - min_y
            )
            
            avg_conf = sum(kp.confidence for kp in all_keypoints) / len(all_keypoints)
            
            return DetectionResult(
                type="upper_body",
                confidence=avg_conf,
                bounding_box=bbox,
                keypoints=all_keypoints[:20]  # Limit keypoints in response
            )
        except Exception as e:
            logger.warning(f"Pose detection failed: {e}")
            return None
    
    def _apply_smart_padding(
        self, 
        result: DetectionResult, 
        image_width: int, 
        image_height: int
    ) -> DetectionResult:
        """
        Apply smart padding based on detection type.
        Different detection types need different padding strategies.
        """
        detection_type = result.type
        bbox = result.bounding_box
        
        # Get padding config for this detection type
        padding_config = self.PADDING_CONFIG.get(
            detection_type, 
            self.PADDING_CONFIG["object"]
        )
        
        # Calculate directional padding
        pad_top = bbox.height * padding_config["top"]
        pad_bottom = bbox.height * padding_config["bottom"]
        pad_left = bbox.width * padding_config["left"]
        pad_right = bbox.width * padding_config["right"]
        
        # Apply padding with image boundary clamping
        new_x = max(0, bbox.x - pad_left)
        new_y = max(0, bbox.y - pad_top)
        new_width = min(image_width - new_x, bbox.width + pad_left + pad_right)
        new_height = min(image_height - new_y, bbox.height + pad_top + pad_bottom)
        
        # Create new result with padded bbox, preserving priority_region
        return DetectionResult(
            type=result.type,
            confidence=result.confidence,
            bounding_box=BoundingBox(
                x=new_x,
                y=new_y,
                width=new_width,
                height=new_height
            ),
            priority_region=result.priority_region,  # Preserve priority region for smart cropping
            keypoints=result.keypoints
        )
    
    def _detect_largest_object(self, image: np.ndarray) -> Optional[DetectionResult]:
        """Fallback: detect largest object of any class"""
        settings = get_settings()
        h, w = image.shape[:2]
        
        results = self._yolo(image, verbose=False)[0]
        
        largest_area = 0
        best_box = None
        best_conf = 0
        best_class = None
        
        for box in results.boxes:
            conf = float(box.conf)
            if conf >= settings.confidence_threshold:
                x1, y1, x2, y2 = box.xyxy[0].tolist()
                area = (x2 - x1) * (y2 - y1)
                if area > largest_area:
                    largest_area = area
                    best_conf = conf
                    best_class = results.names[int(box.cls)]
                    best_box = BoundingBox(
                        x=x1, y=y1,
                        width=x2 - x1,
                        height=y2 - y1
                    )
        
        if best_box:
            result = DetectionResult(
                type=best_class or "object",
                confidence=best_conf,
                bounding_box=best_box
            )
            return self._apply_smart_padding(result, w, h)
        
        return None


# Singleton instance
_detector: Optional[SubjectDetector] = None


def get_detector() -> SubjectDetector:
    """Get the singleton detector instance"""
    global _detector
    if _detector is None:
        _detector = SubjectDetector()
    return _detector
