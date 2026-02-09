"""Pydantic models for API request/response schemas"""

from enum import Enum
from typing import Optional
from pydantic import BaseModel, Field


class FitMode(str, Enum):
    """Available fitting modes for subject detection"""
    FULL_BODY = "full_body"
    UPPER_BODY = "upper_body"
    FACE = "face"
    AUTO = "auto"


class FitStrategy(str, Enum):
    """How to fit the subject into the frame"""
    CONTAIN = "contain"  # Entire subject visible, may have letterboxing
    COVER = "cover"      # Fill frame completely, may crop edges


class BoundingBox(BaseModel):
    """Rectangular bounding box coordinates"""
    x: float = Field(..., description="Top-left X coordinate")
    y: float = Field(..., description="Top-left Y coordinate")
    width: float = Field(..., ge=0, description="Box width")
    height: float = Field(..., ge=0, description="Box height")


class Keypoint(BaseModel):
    """A single keypoint with 2D coordinates and confidence"""
    name: str
    x: float
    y: float
    confidence: float = Field(ge=0, le=1)


class DetectionResult(BaseModel):
    """Result of subject detection"""
    type: str = Field(..., description="Type of detected subject: person, face, object")
    confidence: float = Field(..., ge=0, le=1, description="Detection confidence score")
    bounding_box: BoundingBox
    priority_region: Optional[BoundingBox] = Field(
        default=None, 
        description="Most important sub-region (e.g. face) - used as anchor when cropping"
    )
    keypoints: Optional[list[Keypoint]] = None


class TransformParams(BaseModel):
    """Transform parameters to apply to the image for fitting"""
    scale: float = Field(..., gt=0, description="Scale factor to apply")
    offsetX: float = Field(..., description="X offset after scaling")
    offsetY: float = Field(..., description="Y offset after scaling")
    cropRect: BoundingBox = Field(..., description="Region to crop from original image")
    rotation: float = Field(default=0, description="Rotation in degrees (future use)")


class ImageInfo(BaseModel):
    """Original image information"""
    width: int
    height: int
    format: Optional[str] = None


class FitRequest(BaseModel):
    """Request body for fit endpoint (when using JSON instead of form)"""
    target_width: int = Field(..., gt=0)
    target_height: int = Field(..., gt=0)
    mode: FitMode = FitMode.AUTO
    strategy: FitStrategy = FitStrategy.CONTAIN
    padding: float = Field(default=0.1, ge=0, le=0.5)


class FitResponse(BaseModel):
    """Response from fit endpoint"""
    success: bool
    message: str = ""
    image_info: Optional[ImageInfo] = None
    detection: Optional[DetectionResult] = None
    transform: Optional[TransformParams] = None
    debug_image_url: Optional[str] = None


class HealthResponse(BaseModel):
    """Health check response"""
    status: str = "ok"
    version: str
    models_loaded: bool = False
