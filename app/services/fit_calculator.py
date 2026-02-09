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
            detection: Detection result with bounding box and optional priority_region
            image_width: Original image width
            image_height: Original image height
            target_width: Target frame width
            target_height: Target frame height
            padding_percent: Extra padding around subject (0.0 - 0.5)
            strategy: CONTAIN (show all) or COVER (fill frame)
            
        Returns:
            TransformParams with scale, offset, and crop info
        """
        logger.info(f"[FIT] calculate() called with image={image_width}x{image_height}, target={target_width}x{target_height}")
        
        bbox = detection.bounding_box
        priority_region = detection.priority_region
        
        logger.info(f"[FIT] Detection bbox: {bbox.width:.1f}x{bbox.height:.1f} at ({bbox.x:.1f}, {bbox.y:.1f})")
        if priority_region:
            logger.info(f"[FIT] Priority region: {priority_region.width:.1f}x{priority_region.height:.1f} at ({priority_region.x:.1f}, {priority_region.y:.1f})")
        
        # Add padding to subject bounding box
        padded_bbox = self._add_padding(
            bbox, 
            padding_percent,
            image_width,
            image_height
        )
        
        logger.info(f"[FIT] Padded bbox: {padded_bbox.width:.1f}x{padded_bbox.height:.1f}")
        
        # Calculate target aspect ratio
        target_aspect = target_width / target_height
        
        # Calculate the crop rectangle
        # Uses priority_region (face) as anchor point for smart cropping
        crop_rect = self._calculate_crop_rect(
            padded_bbox,
            target_aspect,
            image_width,
            image_height,
            strategy,
            priority_region  # NEW: pass priority region for anchor
        )
        
        # Calculate scale based on cropRect -> target
        # Since cropRect has same aspect ratio as target, this ensures uniform scale
        scale = target_width / crop_rect.width
        
        # Offset is 0,0 because cropRect matches target aspect ratio exactly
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
        strategy: FitStrategy,
        priority_region: BoundingBox = None
    ) -> BoundingBox:
        """
        Calculate the crop rectangle from the original image.
        
        GUARANTEES: 
        1. cropRect aspect ratio = target aspect ratio (exactly)
        2. cropRect fits completely within image bounds
        """
        image_aspect = image_width / image_height
        
        logger.info(f"[CROP] Image: {image_width}x{image_height}, aspect: {image_aspect:.4f}")
        logger.info(f"[CROP] Target aspect: {target_aspect:.4f}")
        
        # Step 1: Calculate max possible crop size with target aspect ratio
        # This MUST fit within image bounds
        if target_aspect > image_aspect:
            # Target is wider - constrained by image width
            crop_width = float(image_width)
            crop_height = crop_width / target_aspect
        else:
            # Target is taller - constrained by image height
            crop_height = float(image_height)
            crop_width = crop_height * target_aspect
        
        logger.info(f"[CROP] Initial crop size: {crop_width:.1f}x{crop_height:.1f}")
        
        # Safety: ensure crop doesn't exceed image in either dimension
        if crop_width > image_width:
            crop_width = float(image_width)
            crop_height = crop_width / target_aspect
        if crop_height > image_height:
            crop_height = float(image_height)
            crop_width = crop_height * target_aspect
        
        logger.info(f"[CROP] After bounds check: {crop_width:.1f}x{crop_height:.1f}")
        
        # Step 2: Determine anchor point for centering
        # For faces/priority regions, we DON'T center exactly on the face.
        # Instead, we offset the anchor DOWN so that face appears in upper ~1/3 of crop,
        # leaving room for the head/hair above.
        if priority_region:
            anchor_x = priority_region.x + priority_region.width / 2
            # Position face in upper third of crop area
            # This means anchor should be at: face_center + offset_down
            # offset = (crop_height / 2) - (crop_height / 3) = crop_height / 6
            # But we want face at ~30% from top, so anchor offset = 20% of crop_height below face center
            headroom_offset = crop_height * 0.15  # Move anchor down to give headroom
            anchor_y = priority_region.y + priority_region.height / 2 + headroom_offset
            logger.info(f"[CROP] Using priority_region anchor with headroom: ({anchor_x:.1f}, {anchor_y:.1f})")
        else:
            anchor_x = subject_bbox.x + subject_bbox.width / 2
            anchor_y = subject_bbox.y + subject_bbox.height / 2
            logger.info(f"[CROP] Using subject anchor: ({anchor_x:.1f}, {anchor_y:.1f})")
        
        # Step 3: Position crop centered on anchor
        crop_x = anchor_x - crop_width / 2
        crop_y = anchor_y - crop_height / 2
        
        # Step 4: Shift to stay within image bounds
        if crop_x < 0:
            crop_x = 0
        if crop_y < 0:
            crop_y = 0
        if crop_x + crop_width > image_width:
            crop_x = image_width - crop_width
        if crop_y + crop_height > image_height:
            crop_y = image_height - crop_height
        
        # Final safety clamp
        crop_x = max(0.0, crop_x)
        crop_y = max(0.0, crop_y)
        
        logger.info(f"[CROP] Final: {crop_width:.1f}x{crop_height:.1f} at ({crop_x:.1f}, {crop_y:.1f})")
        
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
