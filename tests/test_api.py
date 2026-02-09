"""Tests for API endpoints"""

import pytest
from unittest.mock import patch, MagicMock
from fastapi.testclient import TestClient
import io
from PIL import Image

from app.main import app
from app.models.schemas import DetectionResult, BoundingBox, TransformParams


@pytest.fixture
def client():
    """Test client with mocked detector"""
    with patch('app.api.routes.get_detector') as mock_get_detector:
        mock_detector = MagicMock()
        mock_detector.models_loaded = True
        mock_detector.detect.return_value = DetectionResult(
            type="person",
            confidence=0.9,
            bounding_box=BoundingBox(x=100, y=50, width=200, height=400)
        )
        mock_get_detector.return_value = mock_detector
        
        with TestClient(app, raise_server_exceptions=False) as client:
            yield client


@pytest.fixture
def sample_image_bytes():
    """Create a sample RGB image as bytes"""
    img = Image.new('RGB', (640, 480), color='white')
    buffer = io.BytesIO()
    img.save(buffer, format='JPEG')
    buffer.seek(0)
    return buffer.read()


class TestHealthEndpoint:
    """Tests for /health endpoint"""
    
    def test_health_returns_ok(self, client):
        """Test health check returns OK"""
        response = client.get("/health")
        
        assert response.status_code == 200
        data = response.json()
        assert data["status"] == "ok"
        assert "version" in data


class TestFitEndpoint:
    """Tests for /fit endpoint"""
    
    def test_fit_with_valid_image(self, client, sample_image_bytes):
        """Test /fit with valid image returns transform params"""
        response = client.post(
            "/fit",
            files={"file": ("test.jpg", sample_image_bytes, "image/jpeg")},
            data={
                "target_width": 300,
                "target_height": 400,
                "mode": "auto",
                "padding": 0.1
            }
        )
        
        assert response.status_code == 200
        data = response.json()
        assert data["success"] is True
        assert data["detection"] is not None
        assert data["transform"] is not None
        assert data["transform"]["scale"] > 0
    
    def test_fit_requires_target_dimensions(self, client, sample_image_bytes):
        """Test /fit requires target_width and target_height"""
        response = client.post(
            "/fit",
            files={"file": ("test.jpg", sample_image_bytes, "image/jpeg")},
            data={}  # Missing required fields
        )
        
        assert response.status_code == 422  # Validation error
    
    def test_fit_rejects_non_image(self, client):
        """Test /fit rejects non-image files"""
        response = client.post(
            "/fit",
            files={"file": ("test.txt", b"not an image", "text/plain")},
            data={"target_width": 300, "target_height": 400}
        )
        
        assert response.status_code == 400


class TestDetectEndpoint:
    """Tests for /detect endpoint"""
    
    def test_detect_returns_bounding_box(self, client, sample_image_bytes):
        """Test /detect returns detection result"""
        response = client.post(
            "/detect",
            files={"file": ("test.jpg", sample_image_bytes, "image/jpeg")},
            data={"mode": "auto"}
        )
        
        assert response.status_code == 200
        data = response.json()
        assert data["success"] is True
        assert data["detection"]["type"] == "person"
        assert data["detection"]["bounding_box"]["x"] == 100
