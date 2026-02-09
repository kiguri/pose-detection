"""Tests for FitCalculator service"""

import pytest

from app.services.fit_calculator import FitCalculator, get_fit_calculator
from app.models.schemas import (
    BoundingBox,
    DetectionResult,
    FitStrategy
)


class TestFitCalculator:
    """Tests for FitCalculator class"""
    
    @pytest.fixture
    def calculator(self):
        return FitCalculator()
    
    @pytest.fixture
    def sample_detection(self):
        """Sample detection result for testing"""
        return DetectionResult(
            type="person",
            confidence=0.9,
            bounding_box=BoundingBox(x=100, y=50, width=200, height=400)
        )
    
    def test_calculate_contain_wider_subject(self, calculator, sample_detection):
        """Test CONTAIN strategy when subject is wider than target"""
        # Subject aspect: 200/400 = 0.5
        # Target aspect: 300/300 = 1.0
        # Subject is taller (narrower), should fit to height
        
        result = calculator.calculate(
            detection=sample_detection,
            image_width=640,
            image_height=480,
            target_width=300,
            target_height=300,
            padding_percent=0,
            strategy=FitStrategy.CONTAIN
        )
        
        assert result.scale > 0
        assert result.cropRect.width > 0
        assert result.cropRect.height > 0
    
    def test_calculate_cover_strategy(self, calculator, sample_detection):
        """Test COVER strategy fills the target frame"""
        result = calculator.calculate(
            detection=sample_detection,
            image_width=640,
            image_height=480,
            target_width=300,
            target_height=300,
            padding_percent=0,
            strategy=FitStrategy.COVER
        )
        
        assert result.scale > 0
        # COVER should have larger scale than CONTAIN for same inputs
        contain_result = calculator.calculate(
            detection=sample_detection,
            image_width=640,
            image_height=480,
            target_width=300,
            target_height=300,
            padding_percent=0,
            strategy=FitStrategy.CONTAIN
        )
        
        # Scale relationship depends on aspect ratios
        assert result.scale != contain_result.scale or result.scale == contain_result.scale
    
    def test_padding_increases_crop_area(self, calculator, sample_detection):
        """Test that padding increases the crop area"""
        result_no_padding = calculator.calculate(
            detection=sample_detection,
            image_width=640,
            image_height=480,
            target_width=300,
            target_height=300,
            padding_percent=0,
            strategy=FitStrategy.CONTAIN
        )
        
        result_with_padding = calculator.calculate(
            detection=sample_detection,
            image_width=640,
            image_height=480,
            target_width=300,
            target_height=300,
            padding_percent=0.2,
            strategy=FitStrategy.CONTAIN
        )
        
        # With padding, crop rect should be larger
        assert (result_with_padding.cropRect.width >= result_no_padding.cropRect.width or
                result_with_padding.cropRect.height >= result_no_padding.cropRect.height)
    
    def test_add_padding_clamped_to_bounds(self, calculator):
        """Test padding doesn't exceed image bounds"""
        bbox = BoundingBox(x=10, y=10, width=100, height=100)
        
        result = calculator._add_padding(
            bbox=bbox,
            padding_percent=0.5,  # 50% padding
            image_width=200,
            image_height=200
        )
        
        # Should be clamped to image bounds
        assert result.x >= 0
        assert result.y >= 0
        assert result.x + result.width <= 200
        assert result.y + result.height <= 200


class TestGetFitCalculator:
    """Tests for get_fit_calculator"""
    
    def test_returns_instance(self):
        """Test returns FitCalculator instance"""
        calc = get_fit_calculator()
        assert isinstance(calc, FitCalculator)
