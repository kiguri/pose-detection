"""
Fit Calculator Service.

Calculates transform parameters to fit a detected subject into a target frame.
"""

from app.models.schemas import (
    BoundingBox,
    DetectionResult,
    FitStrategy,
    TransformParams
)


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
        bbox = detection.bounding_box
        priority_region = detection.priority_region
        
        # Add padding to subject bounding box
        padded_bbox = self._add_padding(
            bbox, 
            padding_percent,
            image_width,
            image_height
        )
        

        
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
        

        
        # Safety: ensure crop doesn't exceed image in either dimension
        if crop_width > image_width:
            crop_width = float(image_width)
            crop_height = crop_width / target_aspect
        if crop_height > image_height:
            crop_height = float(image_height)
            crop_width = crop_height * target_aspect
        

        
        # Step 2: Determine anchor point for centering
        # Uses ASPECT-RATIO AWARE positioning:
        # - Wide targets (landscape): balance horizontal, less vertical headroom
        # - Tall targets (portrait): optimize vertical headroom, center horizontal
        if priority_region:
            face_center_x = priority_region.x + priority_region.width / 2
            face_center_y = priority_region.y + priority_region.height / 2
            face_top = priority_region.y
            
            # Calculate aspect ratio factor: how "wide" vs "tall" is the target?
            # > 1 means wide (landscape), < 1 means tall (portrait)
            image_aspect = image_width / image_height
            
            # For HORIZONTAL positioning:
            # Wide targets need more precise horizontal centering
            # Tall targets can be more flexible horizontally
            if target_aspect > 1.0:
                # Wide target - center on face horizontally
                anchor_x = face_center_x
            else:
                # Tall target - can shift slightly to include more body
                # Blend between face center and subject center
                subject_center_x = subject_bbox.x + subject_bbox.width / 2
                blend = min(1.0, target_aspect)  # More portrait = more subject-centered
                anchor_x = face_center_x * blend + subject_center_x * (1 - blend) / 2 + face_center_x * (1 - blend) / 2
            
            # For VERTICAL positioning:
            # Calculate headroom based on how much vertical "compression" the crop does
            crop_to_image_height_ratio = crop_height / image_height
            
            # More compression (smaller crop_height) = need more precise headroom
            # Less compression (larger crop_height) = can be more flexible
            headroom_factor = 0.17 + (1 - crop_to_image_height_ratio) * 0.1
            headroom_factor = min(0.4, max(0.1, headroom_factor))  # Clamp between 0.1-0.4
            
            # Estimate head top
            estimated_head_top = face_top - (priority_region.height * headroom_factor)
            estimated_head_top = max(0, estimated_head_top)
            
            # Margin from top varies with aspect ratio
            # Wide targets: smaller margin (head closer to top edge is OK)
            # Tall targets: larger margin (more breathing room)
            margin_factor = 0.05 if target_aspect > 1.2 else 0.08 if target_aspect > 0.8 else 0.12
            margin_from_top = crop_height * margin_factor
            
            ideal_crop_top = estimated_head_top - margin_from_top
            anchor_y = ideal_crop_top + crop_height / 2
            
            # Clamp anchor to keep crop within image
            min_anchor_y = crop_height / 2
            max_anchor_y = image_height - crop_height / 2
            anchor_y = max(min_anchor_y, min(max_anchor_y, anchor_y))
            
            # Also clamp X
            min_anchor_x = crop_width / 2
            max_anchor_x = image_width - crop_width / 2
            anchor_x = max(min_anchor_x, min(max_anchor_x, anchor_x))
            

        else:
            anchor_x = subject_bbox.x + subject_bbox.width / 2
            anchor_y = subject_bbox.y + subject_bbox.height / 2

        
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
