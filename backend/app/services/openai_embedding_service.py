"""
OpenAI Embedding Service
Generates embeddings using OpenAI API.
"""

from openai import OpenAI
from app.config import settings
from typing import List
import logging
import time

logger = logging.getLogger(__name__)


class OpenAIEmbeddingService:
    """Service for generating embeddings using OpenAI API."""
    
    def __init__(self):
        logger.info("🔧 [OPENAI_INIT] Initializing OpenAI Embedding Service...")
        logger.info(f"   Model: text-embedding-3-small")
        logger.info(f"   Embedding Dimension: 1536")
        
        if settings.OPENAI_API_KEY:
            self.client = OpenAI(api_key=settings.OPENAI_API_KEY)
            logger.info("   ✅ OpenAI client initialized with API key")
        else:
            self.client = None
            logger.warning("   ⚠️  No OpenAI API key found - will use fallback embeddings")
        
        self.model = "text-embedding-3-small"
        self.embedding_dim = 1536
    
    def get_embedding(self, text: str) -> List[float]:
        """Generate embedding for a single text."""
        text_preview = text[:50] + "..." if len(text) > 50 else text
        logger.debug(f"🔮 [OPENAI_EMBED] Generating embedding for text: '{text_preview}'")
        start_time = time.time()
        
        if not self.client:
            logger.warning("   ⚠️  OpenAI client not available, using fallback embedding")
            return self._fallback_embedding()
        
        try:
            response = self.client.embeddings.create(
                model=self.model,
                input=text
            )
            embedding = response.data[0].embedding
            duration = time.time() - start_time
            
            logger.debug(f"   ✅ Generated embedding (dim={len(embedding)}, took {duration:.3f}s)")
            logger.debug(f"   Usage: {response.usage.prompt_tokens} tokens")
            
            return embedding
        except Exception as e:
            duration = time.time() - start_time
            logger.error(f"   ❌ Error getting OpenAI embedding: {str(e)}")
            logger.error(f"   Duration: {duration:.3f}s")
            logger.warning("   ⚠️  Falling back to zero vector")
            return self._fallback_embedding()
    
    def get_embeddings_batch(self, texts: List[str]) -> List[List[float]]:
        """Generate embeddings for multiple texts."""
        logger.info(f"🔮 [OPENAI_EMBED_BATCH] Generating embeddings for {len(texts)} texts...")
        start_time = time.time()
        
        if not self.client:
            logger.warning("   ⚠️  OpenAI client not available, using fallback embeddings")
            return [self._fallback_embedding() for _ in texts]
        
        try:
            logger.debug(f"   Batch size: {len(texts)}")
            logger.debug(f"   Text previews: {[t[:30] + '...' if len(t) > 30 else t for t in texts[:3]]}")
            
            response = self.client.embeddings.create(
                model=self.model,
                input=texts
            )
            
            embeddings = [item.embedding for item in response.data]
            duration = time.time() - start_time
            
            logger.info(f"   ✅ Generated {len(embeddings)} embeddings (took {duration:.3f}s)")
            logger.debug(f"   Usage: {response.usage.prompt_tokens} tokens")
            logger.debug(f"   Avg time per embedding: {duration/len(embeddings):.3f}s")
            
            return embeddings
        except Exception as e:
            duration = time.time() - start_time
            logger.error(f"   ❌ Error getting batch OpenAI embeddings: {str(e)}")
            logger.error(f"   Duration: {duration:.3f}s")
            logger.warning("   ⚠️  Falling back to zero vectors")
            return [self._fallback_embedding() for _ in texts]
    
    def _fallback_embedding(self) -> List[float]:
        """Return zero vector as fallback."""
        logger.debug(f"   🔄 Using fallback zero vector (dim={self.embedding_dim})")
        return [0.0] * self.embedding_dim

