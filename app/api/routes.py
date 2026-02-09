"""API Routes for Image Fit Service"""

import logging
from typing import Annotated
from fastapi import APIRouter, File, Form, UploadFile, HTTPException

from app.models.schemas import (
    FitMode,
    FitStrategy,
    FitResponse,
    HealthResponse,
    ImageInfo,
    DetectionResult
)
from app.config import get_settings
from app.services.detector import get_detector
from app.services.fit_calculator import get_fit_calculator
from app.utils.image_utils import (
    load_image_from_bytes,
    resize_image_if_needed,
    get_image_format
)
from app import __version__

logger = logging.getLogger(__name__)

router = APIRouter()


@router.get("/health", response_model=HealthResponse)
async def health_check() -> HealthResponse:
    """Health check endpoint"""
    detector = get_detector()
    return HealthResponse(
        status="ok",
        version=__version__,
        models_loaded=detector.models_loaded
    )


@router.post("/detect", response_model=FitResponse)
async def detect_subject(
    file: Annotated[UploadFile, File(description="Image file to analyze")],
    mode: Annotated[FitMode, Form()] = FitMode.AUTO
) -> FitResponse:
    """
    Detect subject in image without calculating fit transform.
    Useful for previewing what will be detected.
    """
    settings = get_settings()
    detector = get_detector()
    
    # Validate file
    if not file.content_type or not file.content_type.startswith("image/"):
        raise HTTPException(400, "File must be an image")
    
    # Read and validate size
    content = await file.read()
    if len(content) > settings.max_file_size:
        raise HTTPException(
            413, 
            f"File too large. Max size: {settings.max_file_size // (1024*1024)}MB"
        )
    
    try:
        # Load image
        np_image, pil_image = load_image_from_bytes(content)
        img_format = get_image_format(content)
        
        # Resize if needed
        np_image, resize_scale = resize_image_if_needed(
            np_image, 
            settings.max_image_size
        )
        
        # Detect
        detection = detector.detect(np_image, mode)
        
        if detection is None:
            return FitResponse(
                success=False,
                message="No subject detected in image",
                image_info=ImageInfo(
                    width=pil_image.width,
                    height=pil_image.height,
                    format=img_format
                )
            )
        
        # Scale detection back to original image coordinates if resized
        if resize_scale != 1.0:
            detection = _scale_detection(detection, 1 / resize_scale)
        
        return FitResponse(
            success=True,
            message=f"Detected {detection.type} with confidence {detection.confidence:.2f}",
            image_info=ImageInfo(
                width=pil_image.width,
                height=pil_image.height,
                format=img_format
            ),
            detection=detection
        )
        
    except Exception as e:
        logger.exception("Error during detection")
        raise HTTPException(500, f"Detection failed: {str(e)}")


@router.post("/fit", response_model=FitResponse)
async def fit_image(
    file: Annotated[UploadFile, File(description="Image file to fit")],
    target_width: Annotated[int, Form(gt=0, description="Target frame width")],
    target_height: Annotated[int, Form(gt=0, description="Target frame height")],
    mode: Annotated[FitMode, Form()] = FitMode.AUTO,
    strategy: Annotated[FitStrategy, Form()] = FitStrategy.CONTAIN,
    padding: Annotated[float, Form(ge=0, le=0.5)] = 0.1
) -> FitResponse:
    """
    Detect subject and calculate transform parameters to fit into target frame.
    
    Returns transform parameters that can be applied to Konva.Image:
    - scale: Scale factor to apply
    - offsetX/offsetY: Position offsets
    - cropRect: Region to crop from original image
    """
    settings = get_settings()
    detector = get_detector()
    calculator = get_fit_calculator()
    
    # Validate file
    if not file.content_type or not file.content_type.startswith("image/"):
        raise HTTPException(400, "File must be an image")
    
    # Read and validate size
    content = await file.read()
    if len(content) > settings.max_file_size:
        raise HTTPException(
            413,
            f"File too large. Max size: {settings.max_file_size // (1024*1024)}MB"
        )
    
    try:
        # Load image
        np_image, pil_image = load_image_from_bytes(content)
        img_format = get_image_format(content)
        original_width, original_height = pil_image.width, pil_image.height
        
        # Resize if needed for detection
        np_image, resize_scale = resize_image_if_needed(
            np_image,
            settings.max_image_size
        )
        
        # Detect subject
        detection = detector.detect(np_image, mode)
        
        if detection is None:
            return FitResponse(
                success=False,
                message="No subject detected in image. Try a different mode or image.",
                image_info=ImageInfo(
                    width=original_width,
                    height=original_height,
                    format=img_format
                )
            )
        
        # Scale detection back to original coordinates
        if resize_scale != 1.0:
            detection = _scale_detection(detection, 1 / resize_scale)
        
        # Calculate fit transform
        transform = calculator.calculate(
            detection=detection,
            image_width=original_width,
            image_height=original_height,
            target_width=target_width,
            target_height=target_height,
            padding_percent=padding,
            strategy=strategy
        )
        
        return FitResponse(
            success=True,
            message=f"Successfully calculated fit for {detection.type}",
            image_info=ImageInfo(
                width=original_width,
                height=original_height,
                format=img_format
            ),
            detection=detection,
            transform=transform
        )
        
    except Exception as e:
        logger.exception("Error during fit calculation")
        raise HTTPException(500, f"Fit calculation failed: {str(e)}")


def _scale_detection(detection: DetectionResult, scale: float) -> DetectionResult:
    """Scale detection coordinates by a factor"""
    bbox = detection.bounding_box
    scaled_bbox = type(bbox)(
        x=bbox.x * scale,
        y=bbox.y * scale,
        width=bbox.width * scale,
        height=bbox.height * scale
    )
    
    scaled_keypoints = None
    if detection.keypoints:
        scaled_keypoints = [
            type(kp)(
                name=kp.name,
                x=kp.x * scale,
                y=kp.y * scale,
                confidence=kp.confidence
            )
            for kp in detection.keypoints
        ]
    
    return DetectionResult(
        type=detection.type,
        confidence=detection.confidence,
        bounding_box=scaled_bbox,
        keypoints=scaled_keypoints
    )
