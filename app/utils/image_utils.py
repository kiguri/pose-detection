"""Image processing utilities"""

import io
from PIL import Image, ImageOps
import numpy as np


def load_image_from_bytes(data: bytes) -> tuple[np.ndarray, Image.Image]:
    """
    Load image from bytes and return both numpy array and PIL Image.
    
    Handles EXIF rotation to ensure consistent orientation.
    
    Args:
        data: Raw image bytes
        
    Returns:
        Tuple of (numpy array in RGB, PIL Image)
    """
    pil_image = Image.open(io.BytesIO(data))
    
    # Apply EXIF orientation - this ensures we see the image
    # the same way a browser would display it
    pil_image = ImageOps.exif_transpose(pil_image)
    
    # Convert to RGB if necessary
    if pil_image.mode != "RGB":
        pil_image = pil_image.convert("RGB")
    
    np_image = np.array(pil_image)
    return np_image, pil_image


def resize_image_if_needed(
    image: np.ndarray, 
    max_size: int
) -> tuple[np.ndarray, float]:
    """
    Resize image if it exceeds max_size while maintaining aspect ratio.
    
    Args:
        image: Input numpy array (H, W, C)
        max_size: Maximum dimension (width or height)
        
    Returns:
        Tuple of (resized image, scale factor applied)
    """
    h, w = image.shape[:2]
    max_dim = max(h, w)
    
    if max_dim <= max_size:
        return image, 1.0
    
    scale = max_size / max_dim
    new_w = int(w * scale)
    new_h = int(h * scale)
    
    pil_image = Image.fromarray(image)
    resized = pil_image.resize((new_w, new_h), Image.Resampling.LANCZOS)
    
    return np.array(resized), scale


def get_image_format(data: bytes) -> str | None:
    """Detect image format from bytes"""
    try:
        img = Image.open(io.BytesIO(data))
        return img.format
    except Exception:
        return None
