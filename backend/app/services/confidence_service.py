"""
Service for calculating confidence scores based on data quality metrics.
"""

import logging
from typing import List, Dict
from app.api.schemas import SourceMatch

logger = logging.getLogger(__name__)


def calculate_computed_confidence(
    medicines_found: int,
    source_attribution: List[SourceMatch],
    ai_extracted_count: int,
    query_text: str,
    rag_results: List[Dict]
) -> float:
    """
    Calculate confidence based on actual data quality metrics.
    Returns a confidence score between 0.0 and 1.0.
    
    Factors:
    1. Match quality (exact > generic > semantic > keyword)
    2. Database match rate (how many extracted medicines were found)
    3. Average similarity scores from RAG
    4. Query clarity (length, structure)
    5. Result count vs query complexity
    """
    logger.info("📊 [CONFIDENCE] Calculating computed confidence...")
    logger.info(f"   Medicines found: {medicines_found}")
    logger.info(f"   Source attributions: {len(source_attribution)}")
    logger.info(f"   AI extracted count: {ai_extracted_count}")
    logger.info(f"   RAG results: {len(rag_results)}")
    
    if medicines_found == 0:
        logger.warning("   ⚠️  No medicines found, returning 0.0 confidence")
        return 0.0
    
    confidence_factors = []
    weights = []
    
    # Factor 1: Match Quality (0.0 - 1.0) - Weight: 30%
    if source_attribution:
        match_quality_scores = []
        for attr in source_attribution:
            if attr.database_match:
                if attr.match_type == "exact":
                    match_quality_scores.append(1.0)
                elif attr.match_type in ["generic", "brand"]:
                    match_quality_scores.append(0.9)
                elif attr.match_type == "semantic":
                    if attr.similarity_score:
                        match_quality_scores.append(attr.similarity_score)
                    else:
                        match_quality_scores.append(0.7)
                elif attr.match_type == "keyword":
                    match_quality_scores.append(0.6)
                else:
                    match_quality_scores.append(0.5)
        
        if match_quality_scores:
            avg_match_quality = sum(match_quality_scores) / len(match_quality_scores)
            avg_match_quality = min(1.0, avg_match_quality)  # Cap at 1.0
            confidence_factors.append(avg_match_quality)
            weights.append(0.30)
    
    # Factor 2: Database Match Rate (0.0 - 1.0) - Weight: 25%
    if ai_extracted_count > 0:
        # Count unique extracted medicines that were matched (not total attributions)
        # Multiple RAG results can match the same extracted medicine, so we count unique query_terms
        matched_medicines = set()
        for attr in source_attribution:
            if attr.database_match and attr.match_type != "no_match":
                # Use query_term to identify which extracted medicine was matched
                if attr.query_term:
                    matched_medicines.add(attr.query_term.lower())
        
        matched_count = len(matched_medicines)
        match_rate = min(1.0, matched_count / ai_extracted_count)  # Cap at 1.0 to prevent > 1.0
        logger.debug(f"   Match rate calculation: {matched_count} unique medicines matched out of {ai_extracted_count} extracted = {match_rate:.3f}")
        confidence_factors.append(match_rate)
        weights.append(0.25)
    else:
        if medicines_found > 0:
            confidence_factors.append(0.8)  # Semantic search found relevant results
            weights.append(0.25)
    
    # Factor 3: Average RAG Similarity Scores (0.0 - 1.0) - Weight: 25%
    similarity_scores = []
    for rag_result in rag_results:
        similarity = rag_result.get("similarity")
        if similarity is not None and similarity > 0:
            similarity_scores.append(similarity)
    
    if similarity_scores:
        avg_similarity = sum(similarity_scores) / len(similarity_scores)
        avg_similarity = min(1.0, max(0.0, avg_similarity))  # Clamp between 0.0 and 1.0
        confidence_factors.append(avg_similarity)
        weights.append(0.25)
    else:
        confidence_factors.append(0.6)
        weights.append(0.25)
    
    # Factor 4: Query Clarity (0.0 - 1.0) - Weight: 10%
    query_lower = query_text.lower().strip()
    query_words = len(query_text.split())
    
    medical_terms = ["medicine", "medication", "drug", "pain", "fever", "dosage", "side effect", 
                     "interaction", "contraindication", "prescription"]
    has_medical_terms = any(term in query_lower for term in medical_terms)
    
    if 3 <= query_words <= 20:
        clarity_score = 0.9 if has_medical_terms else 0.7
    elif query_words < 3:
        clarity_score = 0.5
    else:
        clarity_score = 0.8
    
    confidence_factors.append(clarity_score)
    weights.append(0.10)
    
    # Factor 5: Result Count Appropriateness (0.0 - 1.0) - Weight: 10%
    if 1 <= medicines_found <= 15:
        appropriateness = 1.0
    elif medicines_found > 15:
        appropriateness = 0.8
    else:
        appropriateness = 0.5
    
    confidence_factors.append(appropriateness)
    weights.append(0.10)
    
    # Calculate weighted average
    if len(confidence_factors) == len(weights):
        total_weight = sum(weights)
        weighted_sum = sum(factor * weight for factor, weight in zip(confidence_factors, weights))
        final_confidence = weighted_sum / total_weight if total_weight > 0 else 0.5
        
        # Clamp between 0.0 and 1.0
        final_confidence = max(0.0, min(1.0, final_confidence))
        
        logger.info("=" * 80)
        logger.info("📊 [CONFIDENCE] Computed confidence breakdown:")
        weighted_contributions = []
        for i, (factor, weight) in enumerate(zip(confidence_factors, weights)):
            contribution = factor * weight
            weighted_contributions.append(contribution)
            factor_names = ["Match Quality", "Match Rate", "Avg Similarity", "Query Clarity", "Result Appropriateness"]
            logger.info(f"   Factor {i+1} - {factor_names[i]}: {factor:.3f} × {weight:.2f} = {contribution:.3f}")
        logger.info("-" * 80)
        logger.info(f"   Sum of weighted contributions: {sum(weighted_contributions):.3f}")
        logger.info(f"   ✅ Final Confidence: {final_confidence:.3f}")
        logger.info("=" * 80)
        
        return final_confidence
    
    logger.warning("   ⚠️  Confidence calculation incomplete, returning default 0.7")
    return 0.7


