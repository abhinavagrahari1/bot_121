"""
Service for matching AI-extracted medicines with database entries.
"""

import logging
from typing import List, Dict, Tuple, Optional
from app.models.medicine import Medicine

logger = logging.getLogger(__name__)


def calculate_match(ai_extracted: str, db_medicine: Medicine) -> Tuple[float, str]:
    """
    Calculate how well AI extraction matches database entry.
    Returns (confidence, match_type)
    """
    logger.debug(f"🔍 [MATCH] Calculating match: '{ai_extracted}' vs '{db_medicine.name}'")
    
    ai_lower = ai_extracted.lower().strip()
    db_name_lower = db_medicine.name.lower() if db_medicine.name else ""
    db_generic_lower = db_medicine.generic_name.lower() if db_medicine.generic_name else ""
    db_brand_lower = db_medicine.brand_name.lower() if db_medicine.brand_name else ""
    
    # Exact match on name
    if ai_lower == db_name_lower:
        logger.debug(f"   ✅ Exact match on name (confidence: 1.0)")
        return (1.0, "exact")
    
    # Exact match on generic name
    if ai_lower == db_generic_lower:
        logger.debug(f"   ✅ Exact match on generic name (confidence: 0.95)")
        return (0.95, "generic")
    
    # Exact match on brand name
    if ai_lower == db_brand_lower:
        logger.debug(f"   ✅ Exact match on brand name (confidence: 0.95)")
        return (0.95, "brand")
    
    # Partial match (contains)
    if ai_lower in db_name_lower or db_name_lower in ai_lower:
        logger.debug(f"   ✅ Partial match on name (confidence: 0.8)")
        return (0.8, "partial")
    
    if db_generic_lower and (ai_lower in db_generic_lower or db_generic_lower in ai_lower):
        logger.debug(f"   ✅ Partial match on generic name (confidence: 0.75)")
        return (0.75, "generic_partial")
    
    # Fuzzy match
    logger.debug(f"   ⚠️  Fuzzy match (confidence: 0.6)")
    return (0.6, "fuzzy")


def score_medicine_relevance(
    med: Medicine,
    rag_result: Dict,
    query_lower: str,
    ai_extracted_name: str,
    patient_context: Optional[Dict] = None
) -> float:
    """
    Score medicine relevance based on query matching against indications.
    Returns relevance score (higher = more relevant).
    """
    logger.debug(f"📊 [RELEVANCE] Scoring relevance for {med.name}...")
    
    score = 1.0  # Base score for exact match
    logger.debug(f"   Base score: {score}")
    
    # Match query against medicine's actual indications (DATA-DRIVEN)
    if med.indications:
        indications_lower = med.indications.lower()
        query_words = set(query_lower.split())
        indication_words = set(indications_lower.split())
        
        # Count matching words between query and indications
        matching_words = query_words.intersection(indication_words)
        if matching_words:
            # Boost score based on how many words match
            word_boost = len(matching_words) * 0.2
            score += word_boost
            logger.debug(f"   +{word_boost:.2f}: {len(matching_words)} matching words: {matching_words}")
            
            # Extra boost for exact phrase matches
            for word in matching_words:
                if len(word) > 4:  # Skip short words like "for", "the"
                    score += 0.1
                    logger.debug(f"   +0.1: Long word match ({word})")
        
        # Check for semantic matches (e.g., "severe pain" matches "moderate to severe pain")
        query_phrases = [
            "severe pain", "severe ache", "intense pain", "strong pain",
            "minor pain", "minor ache", "mild pain", "mild ache",
            "fever", "arthritis", "headache", "cough", "inflammation"
        ]
        for phrase in query_phrases:
            if phrase in query_lower and phrase in indications_lower:
                score += 0.5  # Strong match
                logger.debug(f"   +0.5: Phrase match ({phrase})")
    
    # Boost if brand name matches query
    if med.brand_name and med.brand_name.lower() in query_lower:
        score += 0.1
        logger.debug(f"   +0.1: Brand name match ({med.brand_name})")
    
    # Apply context-based scoring
    if patient_context:
        from app.services.context_filter_service import score_medicine_by_context
        context_score = score_medicine_by_context(med, patient_context)
        score += context_score  # Can be negative (penalty)
        logger.debug(f"   {context_score:+.2f}: Context score")
    
    logger.debug(f"   ✅ Final relevance score: {score:.2f}")
    return score


def find_best_match_from_indications(
    medicine_results: List[Medicine],
    query_lower: str,
    patient_context: Optional[Dict] = None
) -> Tuple[Optional[Medicine], float]:
    """
    Find the best matching medicine based on query matching against indications.
    Returns (best_match, best_score)
    """
    logger.info(f"🔍 [BEST_MATCH] Finding best match from {len(medicine_results)} medicines...")
    logger.info(f"   Query: '{query_lower}'")
    
    # Filter by context first
    if patient_context:
        from app.services.context_filter_service import filter_medicines_by_context
        medicine_results = filter_medicines_by_context(medicine_results, patient_context)
        logger.info(f"   After context filtering: {len(medicine_results)} medicines")
    
    best_match = None
    best_score = 0.0
    query_words = set(query_lower.split())
    
    for med in medicine_results:
        score = 0.0
        
        # Match query against medicine's actual indications (DATA-DRIVEN)
        if med.indications:
            indications_lower = med.indications.lower()
            indication_words = set(indications_lower.split())
            
            # Count matching words
            matching_words = query_words.intersection(indication_words)
            if matching_words:
                score = len(matching_words) * 0.3
                logger.debug(f"      {med.name}: {score:.2f} from {len(matching_words)} word matches")
                
                # Extra boost for longer, more specific words
                for word in matching_words:
                    if len(word) > 4:
                        score += 0.2
                        logger.debug(f"         +0.2: Long word ({word})")
            
            # Check for phrase matches
            query_phrases = [
                "severe pain", "severe ache", "intense pain", "strong pain",
                "minor pain", "minor ache", "mild pain", "mild ache",
                "fever", "arthritis", "headache", "cough", "inflammation",
                "moderate to severe", "persistent pain"
            ]
            for phrase in query_phrases:
                if phrase in query_lower and phrase in indications_lower:
                    score += 1.0  # Strong phrase match
                    logger.debug(f"         +1.0: Phrase match ({phrase})")
        
        # If no match found in indications, give base score
        if score == 0.0:
            score = 0.1  # Low score if no indication match
            logger.debug(f"      {med.name}: 0.10 (no indication match)")
        
        if score > best_score:
            best_score = score
            best_match = med
            logger.debug(f"      ✅ New best match: {med.name} (score: {score:.2f})")
    
    if best_match:
        logger.info(f"   ✅ Best match: {best_match.name} (score: {best_score:.2f})")
    else:
        logger.warning(f"   ⚠️  No best match found")
    
    return best_match, best_score

