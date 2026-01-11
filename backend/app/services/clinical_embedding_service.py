"""
Clinical-BERT Embedding Service
Generates embeddings using Bio_ClinicalBERT model.
"""

from transformers import AutoTokenizer, AutoModel
import torch
import numpy as np
from typing import List
import logging
import time

logger = logging.getLogger(__name__)


class ClinicalEmbeddingService:
    """Service for generating embeddings using Bio_ClinicalBERT."""
    
    def __init__(self):
        logger.info("🔧 [CLINICAL_INIT] Initializing Clinical-BERT Embedding Service...")
        self.model = None
        self.tokenizer = None
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.embedding_dim = 768  # Bio_ClinicalBERT output dimension
        
        logger.info(f"   Device: {self.device}")
        logger.info(f"   Embedding Dimension: {self.embedding_dim}")
        logger.info("   Model: emilyalsentzer/Bio_ClinicalBERT")
        
        self._load_model()
    
    def _load_model(self):
        """Lazy load the model to avoid loading on import."""
        if self.model is not None and self.tokenizer is not None:
            logger.debug("   ℹ️  Model already loaded, skipping")
            return
        
        try:
            logger.info("   📥 Loading Bio_ClinicalBERT model from HuggingFace...")
            model_name = "emilyalsentzer/Bio_ClinicalBERT"
            load_start = time.time()
            
            self.tokenizer = AutoTokenizer.from_pretrained(model_name)
            logger.debug("   ✅ Tokenizer loaded")
            
            self.model = AutoModel.from_pretrained(model_name)
            logger.debug("   ✅ Model loaded")
            
            self.model.to(self.device)
            logger.debug(f"   ✅ Model moved to {self.device}")
            
            self.model.eval()
            load_duration = time.time() - load_start
            
            logger.info(f"   ✅ Bio_ClinicalBERT loaded successfully (took {load_duration:.2f}s)")
            logger.info(f"   ✅ Model ready for inference on {self.device}")
        except Exception as e:
            logger.error(f"   ❌ Error loading Bio_ClinicalBERT: {str(e)}")
            logger.error(f"   Error type: {type(e).__name__}")
            raise
    
    def get_embedding(self, text: str) -> List[float]:
        """Generate embedding for a single text."""
        text_preview = text[:50] + "..." if len(text) > 50 else text
        logger.debug(f"🏥 [CLINICAL_EMBED] Generating embedding for text: '{text_preview}'")
        start_time = time.time()
        
        if not self.model or not self.tokenizer:
            logger.warning("   ⚠️  Model not loaded, loading now...")
            self._load_model()
        
        try:
            # Tokenize
            logger.debug("   Step 1: Tokenizing text...")
            tokenize_start = time.time()
            inputs = self.tokenizer(
                text,
                return_tensors="pt",
                truncation=True,
                max_length=512,
                padding=True
            ).to(self.device)
            tokenize_duration = time.time() - tokenize_start
            logger.debug(f"   ✅ Tokenized (took {tokenize_duration:.3f}s, tokens: {inputs['input_ids'].shape[1]})")
            
            # Generate embeddings
            logger.debug("   Step 2: Generating embeddings...")
            embed_start = time.time()
            with torch.no_grad():
                outputs = self.model(**inputs)
                # Mean pooling of token embeddings
                embeddings = outputs.last_hidden_state.mean(dim=1).squeeze()
            embed_duration = time.time() - embed_start
            logger.debug(f"   ✅ Embeddings generated (took {embed_duration:.3f}s)")
            
            # Convert to list and move to CPU
            logger.debug("   Step 3: Converting to list...")
            embedding_list = embeddings.cpu().numpy().tolist()
            total_duration = time.time() - start_time
            
            logger.debug(f"   ✅ Embedding complete (dim={len(embedding_list)}, total={total_duration:.3f}s)")
            return embedding_list
            
        except Exception as e:
            duration = time.time() - start_time
            logger.error(f"   ❌ Error generating clinical embedding: {str(e)}")
            logger.error(f"   Duration: {duration:.3f}s")
            logger.warning("   ⚠️  Falling back to zero vector")
            return [0.0] * self.embedding_dim
    
    def get_embeddings_batch(self, texts: List[str]) -> List[List[float]]:
        """Generate embeddings for multiple texts (more efficient)."""
        logger.info(f"🏥 [CLINICAL_EMBED_BATCH] Generating embeddings for {len(texts)} texts...")
        start_time = time.time()
        
        if not self.model or not self.tokenizer:
            logger.warning("   ⚠️  Model not loaded, loading now...")
            self._load_model()
        
        try:
            # Tokenize all texts
            logger.debug("   Step 1: Tokenizing batch...")
            tokenize_start = time.time()
            inputs = self.tokenizer(
                texts,
                return_tensors="pt",
                truncation=True,
                max_length=512,
                padding=True
            ).to(self.device)
            tokenize_duration = time.time() - tokenize_start
            logger.debug(f"   ✅ Tokenized batch (took {tokenize_duration:.3f}s, max_tokens: {inputs['input_ids'].shape[1]})")
            
            # Generate embeddings
            logger.debug("   Step 2: Generating batch embeddings...")
            embed_start = time.time()
            with torch.no_grad():
                outputs = self.model(**inputs)
                # Mean pooling
                embeddings = outputs.last_hidden_state.mean(dim=1)
            embed_duration = time.time() - embed_start
            logger.debug(f"   ✅ Batch embeddings generated (took {embed_duration:.3f}s)")
            
            # Convert to list
            logger.debug("   Step 3: Converting to list...")
            embeddings_list = embeddings.cpu().numpy().tolist()
            total_duration = time.time() - start_time
            
            logger.info(f"   ✅ Generated {len(embeddings_list)} embeddings (took {total_duration:.3f}s)")
            logger.debug(f"   Avg time per embedding: {total_duration/len(embeddings_list):.3f}s")
            
            return embeddings_list
            
        except Exception as e:
            duration = time.time() - start_time
            logger.error(f"   ❌ Error generating batch clinical embeddings: {str(e)}")
            logger.error(f"   Duration: {duration:.3f}s")
            logger.warning("   ⚠️  Falling back to zero vectors")
            return [[0.0] * self.embedding_dim for _ in texts]

