"""Application configuration using Pydantic Settings"""

from pydantic_settings import BaseSettings
from functools import lru_cache


class Settings(BaseSettings):
    """Application settings loaded from environment variables"""
    
    # API Configuration
    api_host: str = "0.0.0.0"
    api_port: int = 8000
    api_title: str = "Image Fit API"
    api_version: str = "0.1.0"
    
    # CORS
    cors_origins: list[str] = ["*"]
    
    # Model Configuration
    yolo_model: str = "yolov8x.pt"  # Extra-large model for highest accuracy
    confidence_threshold: float = 0.5
    
    # Processing Limits (set to very high to effectively disable)
    max_image_size: int = 99999  # max dimension in pixels (effectively unlimited)
    max_file_size: int = 500 * 1024 * 1024  # 500MB (effectively unlimited)
    
    # Fit Defaults
    default_padding_percent: float = 0.1
    
    # Debug
    debug_mode: bool = False
    save_debug_images: bool = False
    debug_output_dir: str = "./debug_output"
    
    model_config = {
        "env_prefix": "FIT_",
        "env_file": ".env",
        "extra": "ignore"
    }


@lru_cache
def get_settings() -> Settings:
    """Get cached settings instance"""
    return Settings()
