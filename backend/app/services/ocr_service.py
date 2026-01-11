"""
OCR service for extracting text from images.
"""

import logging
import pytesseract
from PIL import Image
from io import BytesIO

logger = logging.getLogger(__name__)


class OCRService:
    """Service for extracting text from images using OCR."""
    
    async def extract_text(self, image_bytes: bytes) -> str:
        """
        Extract text from image using OCR.
        
        Args:
            image_bytes: Raw image bytes
            
        Returns:
            Extracted text string
            
        Raises:
            Exception: If OCR extraction fails
        """
        try:
            logger.debug("   📸 Opening image for OCR...")
            image = Image.open(BytesIO(image_bytes))
            logger.debug("   🔍 Running OCR extraction...")
            text = pytesseract.image_to_string(image)
            logger.debug(f"   ✅ OCR extracted {len(text.strip())} characters")
            return text
        except Exception as e:
            logger.error(f"   ❌ OCR extraction failed: {str(e)}")
            raise Exception(f"Error extracting text from image: {str(e)}")

