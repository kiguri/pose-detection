"""
Fit Calculator Service.

Calculates transform parameters to fit a detected subject into a target frame.
"""

import logging
from app.models.schemas import (
    BoundingBox,
    DetectionResult,
    FitStrategy,
    TransformParams
)

logger = logging.getLogger(__name__)


class FitCalculator:
    """
    Calculates how to crop, scale, and position an image
    so that the detected subject fits within a target frame.
    """
    
    def calculate(
        self,
        detection: DetectionResult,
        image_width: int,
        image_height: int,
        target_width: int,
        target_height: int,
        padding_percent: float = 0.1,
        strategy: FitStrategy = FitStrategy.CONTAIN
    ) -> TransformParams:
        """
        Calculate transform parameters to fit subject into target frame.
        
        Args:
            detection: Detection result with bounding box
            image_width: Original image width
            image_height: Original image height
            target_width: Target frame width
            target_height: Target frame height
            padding_percent: Extra padding around subject (0.0 - 0.5)
            strategy: CONTAIN (show all) or COVER (fill frame)
            
        Returns:
            TransformParams with scale, offset, and crop info
        """
        bbox = detection.bounding_box
        
        # Add padding to subject bounding box
        padded_bbox = self._add_padding(
            bbox, 
            padding_percent,
            image_width,
            image_height
        )
        
        # Calculate target aspect ratio
        target_aspect = target_width / target_height
        
        # Calculate the crop rectangle FIRST
        # This ensures cropRect has the same aspect ratio as target
        crop_rect = self._calculate_crop_rect(
            padded_bbox,
            target_aspect,
            image_width,
            image_height,
            strategy
        )
        
        # Now calculate scale based on cropRect -> target
        # Since cropRect has same aspect ratio as target, we can use either dimension
        # This ensures NO distortion (uniform scale)
        scale = target_width / crop_rect.width
        
        # Offset is 0,0 because cropRect matches target aspect ratio exactly
        # The cropped image, when scaled, will fill the target frame perfectly
        offset_x = 0
        offset_y = 0
        
        return TransformParams(
            scale=scale,
            offsetX=offset_x,
            offsetY=offset_y,
            cropRect=crop_rect
        )
    
    def _add_padding(
        self,
        bbox: BoundingBox,
        padding_percent: float,
        image_width: int,
        image_height: int
    ) -> BoundingBox:
        """Add percentage-based padding to bounding box, clamped to image bounds."""
        pad_x = bbox.width * padding_percent
        pad_y = bbox.height * padding_percent
        
        new_x = max(0, bbox.x - pad_x)
        new_y = max(0, bbox.y - pad_y)
        new_width = min(image_width - new_x, bbox.width + 2 * pad_x)
        new_height = min(image_height - new_y, bbox.height + 2 * pad_y)
        
        return BoundingBox(
            x=new_x,
            y=new_y,
            width=new_width,
            height=new_height
        )
    
    def _calculate_crop_rect(
        self,
        subject_bbox: BoundingBox,
        target_aspect: float,
        image_width: int,
        image_height: int,
        strategy: FitStrategy
    ) -> BoundingBox:
        """
        Calculate the crop rectangle from the original image.
        GUARANTEES: cropRect aspect ratio = target aspect ratio (exactly)
        
        Strategy:
        1. Calculate cropRect that contains subject with exact target aspect ratio
        2. If cropRect exceeds image bounds, find the maximum possible size
           with correct aspect ratio that fits in the image
        3. Center on subject as much as possible
        """
        image_aspect = image_width / image_height
        
        # Step 1: Calculate max possible crop size with target aspect ratio
        # This is the largest rectangle with target_aspect that fits in image
        if target_aspect > image_aspect:
            # Target is wider - constrained by image width
            max_crop_width = image_width
            max_crop_height = max_crop_width / target_aspect
        else:
            # Target is taller - constrained by image height
            max_crop_height = image_height
            max_crop_width = max_crop_height * target_aspect
        
        # Step 2: Calculate minimum crop size to contain subject
        # Expand subject bbox to match target aspect ratio (COVER strategy)
        subject_aspect = subject_bbox.width / subject_bbox.height
        
        if subject_aspect > target_aspect:
            # Subject is wider - height needs to increase
            min_crop_width = subject_bbox.width
            min_crop_height = min_crop_width / target_aspect
        else:
            # Subject is taller - width needs to increase
            min_crop_height = subject_bbox.height
            min_crop_width = min_crop_height * target_aspect
        
        # Step 3: Choose the appropriate size
        # Use minimum size that contains subject, capped at max size
        crop_width = min(min_crop_width, max_crop_width)
        crop_height = min(min_crop_height, max_crop_height)
        
        # Re-enforce exact aspect ratio after capping
        # If capped by width, recalculate height; if capped by height, recalculate width
        if min_crop_width > max_crop_width:
            crop_width = max_crop_width
            crop_height = crop_width / target_aspect
        if min_crop_height > max_crop_height:
            crop_height = max_crop_height
            crop_width = crop_height * target_aspect
        
        # Step 4: Position centered on subject
        subject_center_x = subject_bbox.x + subject_bbox.width / 2
        subject_center_y = subject_bbox.y + subject_bbox.height / 2
        
        crop_x = subject_center_x - crop_width / 2
        crop_y = subject_center_y - crop_height / 2
        
        # Step 5: Shift to stay within image bounds
        if crop_x < 0:
            crop_x = 0
        if crop_y < 0:
            crop_y = 0
        if crop_x + crop_width > image_width:
            crop_x = image_width - crop_width
        if crop_y + crop_height > image_height:
            crop_y = image_height - crop_height
        
        # Final safety clamp
        crop_x = max(0, crop_x)
        crop_y = max(0, crop_y)
        crop_width = min(crop_width, image_width - crop_x)
        crop_height = min(crop_height, image_height - crop_y)
        
        # FINAL GUARANTEE: Ensure exact aspect ratio
        # Adjust height based on width (width takes priority)
        final_height = crop_width / target_aspect
        if final_height <= image_height - crop_y:
            crop_height = final_height
        else:
            # Height constrained - adjust width instead
            crop_height = image_height - crop_y
            crop_width = crop_height * target_aspect
        
        return BoundingBox(
            x=crop_x,
            y=crop_y,
            width=crop_width,
            height=crop_height
        )


# Singleton instance
_calculator = FitCalculator()


def get_fit_calculator() -> FitCalculator:
    """Get the singleton fit calculator instance"""
    return _calculator
