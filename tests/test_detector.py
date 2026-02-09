"""Tests for SubjectDetector service"""

import pytest
import numpy as np
from unittest.mock import Mock, patch, MagicMock

from app.services.detector import SubjectDetector, get_detector
from app.models.schemas import FitMode, DetectionResult


class TestSubjectDetector:
    """Tests for SubjectDetector class"""
    
    def test_init(self):
        """Test detector initialization"""
        detector = SubjectDetector()
        assert detector._yolo is None
        assert detector._pose is None
        assert detector._face_mesh is None
        assert detector.models_loaded is False
    
    def test_detect_without_loading_models_raises(self):
        """Test that detect() raises error if models not loaded"""
        detector = SubjectDetector()
        dummy_image = np.zeros((100, 100, 3), dtype=np.uint8)
        
        with pytest.raises(RuntimeError, match="Models not loaded"):
            detector.detect(dummy_image, FitMode.AUTO)
    
    @patch('app.services.detector.YOLO')
    @patch('app.services.detector.mp')
    def test_load_models(self, mock_mp, mock_yolo):
        """Test model loading"""
        # Setup mocks
        mock_mp.solutions.pose.Pose.return_value = MagicMock()
        mock_mp.solutions.face_mesh.FaceMesh.return_value = MagicMock()
        
        detector = SubjectDetector()
        detector.load_models()
        
        assert detector.models_loaded is True
        mock_yolo.assert_called_once()
    
    @patch('app.services.detector.YOLO')
    @patch('app.services.detector.mp')
    def test_detect_person_yolo(self, mock_mp, mock_yolo):
        """Test person detection with YOLO"""
        # Setup YOLO mock
        mock_box = Mock()
        mock_box.cls = 0  # Person class
        mock_box.conf = 0.9
        mock_box.xyxy = [np.array([100, 50, 300, 400])]
        
        mock_result = Mock()
        mock_result.boxes = [mock_box]
        mock_yolo_instance = Mock()
        mock_yolo_instance.return_value = [mock_result]
        mock_yolo.return_value = mock_yolo_instance
        
        # Setup MediaPipe mocks
        mock_mp.solutions.pose.Pose.return_value = MagicMock()
        mock_mp.solutions.face_mesh.FaceMesh.return_value = MagicMock()
        
        detector = SubjectDetector()
        detector.load_models()
        
        # Create test image
        test_image = np.zeros((480, 640, 3), dtype=np.uint8)
        
        result = detector._detect_person_yolo(test_image)
        
        assert result is not None
        assert result.type == "person"
        assert result.confidence == 0.9
        assert result.bounding_box.x == 100
        assert result.bounding_box.y == 50
        assert result.bounding_box.width == 200
        assert result.bounding_box.height == 350


class TestGetDetector:
    """Tests for get_detector singleton"""
    
    def test_returns_same_instance(self):
        """Test that get_detector returns singleton"""
        # Reset singleton for test
        import app.services.detector as detector_module
        detector_module._detector = None
        
        detector1 = get_detector()
        detector2 = get_detector()
        
        assert detector1 is detector2
