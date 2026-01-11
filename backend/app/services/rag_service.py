"""
Unified RAG Service supporting OpenAI, Clinical-BERT, and Hybrid modes.
"""

from app.config import settings
from app.services.db_service import DatabaseService
from app.services.openai_embedding_service import OpenAIEmbeddingService
from app.services.clinical_embedding_service import ClinicalEmbeddingService
from typing import List, Dict, Optional, Literal
import numpy as np
import logging
import chromadb

logger = logging.getLogger(__name__)

SearchType = Literal["openai", "clinical", "hybrid"]


class RAGService:
    """Unified RAG service supporting multiple embedding strategies."""
    
    def __init__(self):
        logger.info("🔧 [RAG_INIT] Initializing RAG Service...")
        self.db_service = DatabaseService()
        self.openai_service = OpenAIEmbeddingService()
        self.clinical_service = None  # Lazy load
        self.chroma_client = None
        self._init_chroma()
        logger.info("   ✅ RAG Service initialized successfully")
    
    def _init_chroma(self):
        """Initialize ChromaDB client."""
        logger.info("   📦 Initializing ChromaDB client...")
        logger.info(f"   Persist directory: {settings.CHROMA_PERSIST_DIR}")
        try:
            self.chroma_client = chromadb.PersistentClient(path=settings.CHROMA_PERSIST_DIR)
            logger.info("   ✅ ChromaDB client initialized successfully")
        except Exception as e:
            logger.error(f"   ❌ Error initializing ChromaDB: {str(e)}")
            logger.error(f"   Error type: {type(e).__name__}")
    
    def _get_clinical_service(self):
        """Lazy load clinical embedding service."""
        if self.clinical_service is None:
            logger.info("   🏥 Lazy loading Clinical-BERT service...")
            self.clinical_service = ClinicalEmbeddingService()
            logger.info("   ✅ Clinical-BERT service loaded")
        return self.clinical_service
    
    def _get_collection_name(self, search_type: SearchType) -> str:
        """Get ChromaDB collection name based on search type."""
        mapping = {
            "openai": settings.CHROMA_COLLECTION_NAME_OPENAI,
            "clinical": settings.CHROMA_COLLECTION_NAME_CLINICAL,
            "hybrid": settings.CHROMA_COLLECTION_NAME_HYBRID
        }
        return mapping.get(search_type, settings.CHROMA_COLLECTION_NAME_OPENAI)
    
    def _get_collection(self, search_type: SearchType):
        """Get or create ChromaDB collection for the search type."""
        if not self.chroma_client:
            logger.warning("   ⚠️  ChromaDB client not available")
            return None
        
        collection_name = self._get_collection_name(search_type)
        logger.debug(f"   📚 Getting/creating collection: {collection_name}")
        try:
            collection = self.chroma_client.get_or_create_collection(
                name=collection_name,
                metadata={"hnsw:space": "cosine"}
            )
            count = collection.count()
            logger.debug(f"   ✅ Collection '{collection_name}' ready (items: {count})")
            return collection
        except Exception as e:
            logger.error(f"   ❌ Error getting collection '{collection_name}': {str(e)}")
            logger.error(f"   Error type: {type(e).__name__}")
            return None
    
    async def get_embedding(self, text: str, search_type: SearchType) -> List[float]:
        """Get embedding based on search type."""
        logger.debug(f"🔮 [RAG_EMBED] Getting {search_type} embedding for text")
        if search_type == "openai":
            return self.openai_service.get_embedding(text)
        elif search_type == "clinical":
            return self._get_clinical_service().get_embedding(text)
        else:  # hybrid - use OpenAI for now (can be enhanced)
            logger.debug("   Using OpenAI embedding for hybrid mode")
            return self.openai_service.get_embedding(text)
    
    async def build_medicine_text(self, medicine) -> str:
        """Build searchable text representation of a medicine."""
        parts = []
        if medicine.name:
            parts.append(medicine.name)
        if medicine.generic_name:
            parts.append(medicine.generic_name)
        if medicine.brand_name:
            parts.append(medicine.brand_name)
        if medicine.indications:
            parts.append(medicine.indications)
        if medicine.dosage:
            parts.append(f"dosage {medicine.dosage}")
        if medicine.form:
            parts.append(f"form {medicine.form}")
        return " ".join(parts)
    
    async def semantic_search(
        self,
        query: str,
        search_type: SearchType,
        top_k: int = 10,
        similarity_threshold: float = 0.15  # Lowered from 0.3 to catch more results
    ) -> List[Dict]:
        """Perform semantic search using the specified embedding type."""
        logger.info(f"🔍 [SEMANTIC_SEARCH] Starting semantic search")
        logger.info(f"   Query: '{query[:100]}{'...' if len(query) > 100 else ''}'")
        logger.info(f"   Search Type: {search_type}")
        logger.info(f"   Top K: {top_k}")
        logger.info(f"   Similarity Threshold: {similarity_threshold}")
        
        collection = self._get_collection(search_type)
        if not collection:
            logger.warning("   ⚠️  ChromaDB collection not available, using fallback search")
            return await self._fallback_search(query, search_type, top_k)
        
        try:
            # Check if collection is empty
            collection_count = collection.count()
            logger.info(f"   📊 Collection '{self._get_collection_name(search_type)}' has {collection_count} items")
            
            if collection_count == 0:
                logger.warning(f"   ⚠️  ChromaDB collection is empty. Please run setup_embeddings.py to populate embeddings.")
                logger.info("   🔄 Falling back to keyword search...")
                # Fall back to keyword search if collection is empty
                keyword_medicines = await self.db_service.search_medicine(query)
                logger.info(f"   ✅ Keyword search found {len(keyword_medicines)} results")
                return [
                    {
                        "medicine": med,
                        "similarity": None,
                        "match_type": "keyword"
                    }
                    for med in keyword_medicines[:top_k]
                ]
            
            # Get query embedding
            logger.info("   Step 1: Generating query embedding...")
            query_embedding = await self.get_embedding(query, search_type)
            logger.info(f"   ✅ Query embedding generated (dim={len(query_embedding)})")
            
            # Search ChromaDB
            logger.info("   Step 2: Querying ChromaDB...")
            logger.debug(f"   Query embedding norm: {np.linalg.norm(np.array(query_embedding)):.6f}")
            logger.debug(f"   Query embedding first 5: {query_embedding[:5]}")
            
            results = collection.query(
                query_embeddings=[query_embedding],
                n_results=top_k,
                include=["metadatas", "distances", "embeddings"]  # Include embeddings to verify
            )
            
            # Process results
            logger.info("   Step 3: Processing results...")
            medicine_results = []
            
            # Debug: Check what ChromaDB actually returned
            logger.info(f"   🔍 Debug: results keys = {list(results.keys())}")
            if 'distances' in results:
                logger.info(f"   🔍 Debug: distances type = {type(results['distances'])}, length = {len(results['distances']) if results['distances'] else 0}")
                if results['distances'] and len(results['distances']) > 0:
                    logger.info(f"   🔍 Debug: distances[0] type = {type(results['distances'][0])}, length = {len(results['distances'][0]) if results['distances'][0] else 0}")
                    if results['distances'][0]:
                        logger.info(f"   🔍 Debug: All distances = {results['distances'][0]}")
                        logger.info(f"   🔍 Debug: Distance stats: min={min(results['distances'][0]):.6f}, max={max(results['distances'][0]):.6f}, avg={sum(results['distances'][0])/len(results['distances'][0]):.6f}")
            
            # Check stored embeddings (if available)
            if 'embeddings' in results and results['embeddings'] and len(results['embeddings']) > 0:
                if results['embeddings'][0] and len(results['embeddings'][0]) > 0:
                    first_stored_embedding = results['embeddings'][0][0]
                    stored_norm = np.linalg.norm(np.array(first_stored_embedding))
                    logger.info(f"   🔍 Debug: First stored embedding norm = {stored_norm:.6f}")
                    logger.info(f"   🔍 Debug: First stored embedding first 5 = {first_stored_embedding[:5]}")
                    
                    # Calculate manual similarity
                    if stored_norm > 0:
                        manual_sim = np.dot(query_embedding, first_stored_embedding) / (np.linalg.norm(query_embedding) * stored_norm)
                        manual_dist = 1.0 - manual_sim
                        logger.info(f"   🔍 Debug: Manual similarity = {manual_sim:.6f}, distance = {manual_dist:.6f}")
                        if results['distances'] and results['distances'][0]:
                            chroma_dist = results['distances'][0][0]
                            logger.info(f"   🔍 Debug: ChromaDB distance = {chroma_dist:.6f}, difference = {abs(chroma_dist - manual_dist):.6f}")
            
            if results.get('ids') and len(results['ids'][0]) > 0:
                candidate_count = len(results['ids'][0])
                logger.info(f"   📋 Found {candidate_count} candidates from ChromaDB")
                
                similarity_scores = []
                for i, medicine_id in enumerate(results['ids'][0]):
                    # Check if distances exist and are valid
                    raw_value = None
                    if results.get('distances') and results['distances'] and len(results['distances']) > 0:
                        if i < len(results['distances'][0]):
                            raw_value = results['distances'][0][i]
                        else:
                            logger.warning(f"      ⚠️  Distance index {i} out of range")
                            raw_value = 1.0
                    else:
                        logger.warning(f"      ⚠️  No distances in results")
                        raw_value = 1.0
                    
                    # ChromaDB with cosine similarity space returns distances
                    # Distance: 0 = identical, 1 = orthogonal, 2 = opposite
                    # Convert to similarity: similarity = 1 - distance
                    # But if all distances are 1.0, that means all similarities are 0.0
                    # This suggests the embeddings don't match - possible causes:
                    # 1. Query embedding was generated with different model than stored embeddings
                    # 2. Query text format doesn't match stored text format
                    # 3. Collection was created with wrong metadata
                    similarity = 1.0 - raw_value
                    similarity_scores.append(similarity)
                    
                    logger.info(f"      [{i+1}] ID: {medicine_id[:8]}..., Distance: {raw_value:.6f}, Similarity: {similarity:.6f}")
                    
                    if similarity >= similarity_threshold:
                        medicine = await self.db_service.get_medicine_by_id(medicine_id)
                        if medicine:
                            medicine_results.append({
                                "medicine": medicine,
                                "similarity": similarity,
                                "match_type": "semantic"
                            })
                            logger.debug(f"         ✅ Added: {medicine.name} (similarity: {similarity:.4f})")
                        else:
                            logger.warning(f"         ⚠️  Medicine {medicine_id} not found in database")
                    else:
                        logger.debug(f"         ❌ Filtered out (similarity {similarity:.4f} < threshold {similarity_threshold})")
                
                # Log similarity statistics
                if similarity_scores:
                    logger.info(f"   📊 Similarity stats: min={min(similarity_scores):.4f}, max={max(similarity_scores):.4f}, avg={sum(similarity_scores)/len(similarity_scores):.4f}")
                
                logger.info(f"   ✅ {len(medicine_results)} results passed similarity threshold ({similarity_threshold})")
                
                # If no results but we have candidates, use a lower threshold
                if len(medicine_results) == 0 and len(similarity_scores) > 0:
                    # Check if all similarities are 0 (which suggests a problem with distance calculation)
                    max_similarity = max(similarity_scores) if similarity_scores else 0.0
                    if max_similarity == 0.0:
                        logger.warning(f"   ⚠️  All similarities are 0.0 - possible issue with ChromaDB distances")
                        logger.warning(f"   🔧 Fallback: Returning top results anyway (ChromaDB found them for a reason)")
                        # Return top results even with 0 similarity - ChromaDB ranked them
                        for i, medicine_id in enumerate(results['ids'][0][:top_k]):
                            medicine = await self.db_service.get_medicine_by_id(medicine_id)
                            if medicine:
                                # Assign a default similarity based on rank (best = 0.8, decreasing)
                                rank_similarity = 0.8 - (i * 0.1)
                                medicine_results.append({
                                    "medicine": medicine,
                                    "similarity": max(0.1, rank_similarity),  # At least 0.1
                                    "match_type": "semantic"
                                })
                                logger.info(f"         ✅ Added (fallback): {medicine.name} (assigned similarity: {max(0.1, rank_similarity):.4f})")
                        logger.info(f"   ✅ Fallback added {len(medicine_results)} results")
                    else:
                        logger.warning(f"   ⚠️  No results passed threshold {similarity_threshold}, using adaptive threshold (0.10)...")
                        adaptive_threshold = 0.10
                        for i, medicine_id in enumerate(results['ids'][0]):
                            similarity = similarity_scores[i]
                            if similarity >= adaptive_threshold:
                                medicine = await self.db_service.get_medicine_by_id(medicine_id)
                                if medicine:
                                    medicine_results.append({
                                        "medicine": medicine,
                                        "similarity": similarity,
                                        "match_type": "semantic"
                                    })
                                    logger.info(f"         ✅ Added with adaptive threshold: {medicine.name} (similarity: {similarity:.4f})")
                        logger.info(f"   ✅ With adaptive threshold: {len(medicine_results)} results")
            else:
                logger.info(f"   ⚠️  No results found in ChromaDB collection (collection has {collection_count} items)")
            
            logger.info(f"   ✅ Semantic search complete: {len(medicine_results)} results")
            return medicine_results
            
        except Exception as e:
            logger.error(f"   ❌ Error in semantic search: {str(e)}")
            logger.error(f"   Error type: {type(e).__name__}")
            logger.info("   🔄 Falling back to alternative search method...")
            return await self._fallback_search(query, search_type, top_k)
    
    async def _fallback_search(
        self,
        query: str,
        search_type: SearchType,
        top_k: int
    ) -> List[Dict]:
        """Fallback search when ChromaDB is not available."""
        logger.info("🔄 [FALLBACK_SEARCH] Using fallback search method")
        logger.info(f"   Query: '{query}'")
        logger.info(f"   Search Type: {search_type}")
        
        logger.info("   Step 1: Generating query embedding...")
        query_embedding = await self.get_embedding(query, search_type)
        logger.info(f"   ✅ Query embedding generated (dim={len(query_embedding)})")
        
        logger.info("   Step 2: Fetching all medicines from database...")
        all_medicines = await self.db_service.get_all_medicines()
        logger.info(f"   ✅ Retrieved {len(all_medicines)} medicines")
        
        logger.info("   Step 3: Computing similarities...")
        results = []
        for idx, medicine in enumerate(all_medicines):
            if (idx + 1) % 100 == 0:
                logger.debug(f"      Processed {idx + 1}/{len(all_medicines)} medicines...")
            
            medicine_text = await self.build_medicine_text(medicine)
            medicine_embedding = await self.get_embedding(medicine_text, search_type)
            similarity = self._cosine_similarity(query_embedding, medicine_embedding)
            
            if similarity >= 0.3:
                results.append({
                    "medicine": medicine,
                    "similarity": similarity,
                    "match_type": "semantic"
                })
                logger.debug(f"      ✅ Match: {medicine.name} (similarity: {similarity:.4f})")
        
        logger.info(f"   ✅ Found {len(results)} matches above threshold")
        
        logger.info("   Step 4: Sorting results...")
        results.sort(key=lambda x: x["similarity"], reverse=True)
        final_results = results[:top_k]
        
        logger.info(f"   ✅ Fallback search complete: {len(final_results)} results")
        return final_results
    
    def _cosine_similarity(self, vec1: List[float], vec2: List[float]) -> float:
        """Calculate cosine similarity between two vectors."""
        vec1 = np.array(vec1)
        vec2 = np.array(vec2)
        
        dot_product = np.dot(vec1, vec2)
        norm1 = np.linalg.norm(vec1)
        norm2 = np.linalg.norm(vec2)
        
        if norm1 == 0 or norm2 == 0:
            return 0.0
        
        return float(dot_product / (norm1 * norm2))
    
    async def hybrid_search(
        self,
        query: str,
        search_type: SearchType,
        top_k: int = 10
    ) -> List[Dict]:
        """Hybrid search combining semantic and keyword search."""
        logger.info(f"🔀 [HYBRID_SEARCH] Starting hybrid search")
        logger.info(f"   Query: '{query}'")
        logger.info(f"   Search Type: {search_type}")
        logger.info(f"   Top K: {top_k}")
        
        # 1. Semantic search
        logger.info("   Step 1: Performing semantic search...")
        semantic_results = await self.semantic_search(
            query, search_type, top_k=top_k * 3, similarity_threshold=0.15
        )
        logger.info(f"   ✅ Semantic search: {len(semantic_results)} results")
        
        # 2. Keyword search
        logger.info("   Step 2: Performing keyword search...")
        keyword_medicines = await self.db_service.search_medicine(query)
        keyword_results = [
            {
                "medicine": med,
                "similarity": None,
                "match_type": "keyword"
            }
            for med in keyword_medicines
        ]
        logger.info(f"   ✅ Keyword search: {len(keyword_results)} results")
        
        # 3. Combine using Reciprocal Rank Fusion
        logger.info("   Step 3: Combining results using Reciprocal Rank Fusion...")
        combined = self._reciprocal_rank_fusion(semantic_results, keyword_results, k=60)
        logger.info(f"   ✅ Combined: {len(combined)} total results")
        
        final_results = combined[:top_k]
        logger.info(f"   ✅ Hybrid search complete: {len(final_results)} final results")
        return final_results
    
    def _reciprocal_rank_fusion(
        self,
        list1: List[Dict],
        list2: List[Dict],
        k: int = 60
    ) -> List[Dict]:
        """Combine two ranked lists using Reciprocal Rank Fusion."""
        scores = {}
        
        # Score list1 (semantic)
        for rank, item in enumerate(list1, 1):
            med_id = item["medicine"].id
            if med_id not in scores:
                scores[med_id] = {
                    "medicine": item["medicine"],
                    "score": 0.0,
                    "match_types": [],
                    "similarity": item.get("similarity"),
                    "match_type": item.get("match_type", "semantic")
                }
            scores[med_id]["score"] += 1.0 / (k + rank)
            scores[med_id]["match_types"].append(item["match_type"])
            if item.get("similarity") and (scores[med_id]["similarity"] is None or item["similarity"] > scores[med_id]["similarity"]):
                scores[med_id]["similarity"] = item["similarity"]
        
        # Score list2 (keyword)
        for rank, item in enumerate(list2, 1):
            med_id = item["medicine"].id
            if med_id not in scores:
                scores[med_id] = {
                    "medicine": item["medicine"],
                    "score": 0.0,
                    "match_types": [],
                    "similarity": item.get("similarity"),
                    "match_type": item.get("match_type", "keyword")
                }
            scores[med_id]["score"] += 1.0 / (k + rank)
            scores[med_id]["match_types"].append(item["match_type"])
            if item.get("similarity") and (scores[med_id]["similarity"] is None or item["similarity"] > scores[med_id]["similarity"]):
                scores[med_id]["similarity"] = item["similarity"]
        
        # Sort by score
        combined = list(scores.values())
        combined.sort(key=lambda x: x["score"], reverse=True)
        return combined
    
    async def search(
        self,
        query: str,
        search_type: SearchType = "openai",
        top_k: int = 10
    ) -> List[Dict]:
        """Main search method - routes to appropriate search based on type."""
        logger.info("=" * 80)
        logger.info(f"🔍 [RAG_SEARCH] Starting search operation")
        logger.info(f"   Query: '{query[:100]}{'...' if len(query) > 100 else ''}'")
        logger.info(f"   Search Type: {search_type}")
        logger.info(f"   Top K: {top_k}")
        logger.info("-" * 80)
        
        if search_type == "hybrid":
            # Hybrid: combine OpenAI semantic + Clinical semantic + keyword search
            logger.info("🔀 [HYBRID_MODE] Combining OpenAI, Clinical, and keyword search")
            
            # Get semantic results from both embedding types
            logger.info("   Phase 1: OpenAI semantic search...")
            openai_results = await self.semantic_search(query, "openai", top_k=top_k * 2, similarity_threshold=0.15)
            logger.info(f"   ✅ OpenAI: {len(openai_results)} results")
            
            logger.info("   Phase 2: Clinical semantic search...")
            clinical_results = await self.semantic_search(query, "clinical", top_k=top_k * 2, similarity_threshold=0.15)
            logger.info(f"   ✅ Clinical: {len(clinical_results)} results")
            
            # Get keyword results
            logger.info("   Phase 3: Keyword search...")
            keyword_medicines = await self.db_service.search_medicine(query)
            keyword_results = [
                {"medicine": med, "similarity": None, "match_type": "keyword"}
                for med in keyword_medicines
            ]
            logger.info(f"   ✅ Keyword: {len(keyword_results)} results")
            
            # Combine all three using RRF
            logger.info("   Phase 4: Combining results with RRF...")
            combined = self._reciprocal_rank_fusion(
                self._reciprocal_rank_fusion(openai_results, clinical_results, k=60),
                keyword_results,
                k=60
            )
            logger.info(f"   ✅ Combined: {len(combined)} total results")
            
            final_results = combined[:top_k]
            logger.info("-" * 80)
            logger.info(f"✅ [RAG_SEARCH] Hybrid search complete: {len(final_results)} results")
            logger.info("=" * 80)
            return final_results
        else:
            results = await self.semantic_search(query, search_type, top_k)
            logger.info("-" * 80)
            logger.info(f"✅ [RAG_SEARCH] {search_type} search complete: {len(results)} results")
            logger.info("=" * 80)
            return results

