"""
Service for building source attribution from RAG results.
"""

import logging
from typing import List, Dict, Tuple, Optional
from app.api.schemas import MedicineResponse, SourceMatch
from app.models.medicine import Medicine
from app.services.matching_service import calculate_match, score_medicine_relevance

logger = logging.getLogger(__name__)


async def build_source_attribution(
    medicines: List[str],
    rag_results: List[Dict],
    search_query: str,
    query_text: str,
    db_service,
    patient_context: Optional[Dict] = None
) -> Tuple[List[MedicineResponse], List[SourceMatch]]:
    """
    Build comprehensive source attribution for all medicines.
    Returns (medicine_results, source_attribution)
    """
    logger.info("🔗 [ATTRIBUTION] Building source attribution (grounding)...")
    logger.info(f"   AI-extracted medicines: {medicines}")
    logger.info(f"   RAG results: {len(rag_results)}")
    logger.info(f"   Search query: '{search_query}'")
    
    medicine_results = []
    source_attribution = []
    rag_results_by_id = {}
    
    # Filter RAG results by context BEFORE processing
    if patient_context:
        logger.info("   🔍 Filtering RAG results by patient context...")
        from app.services.context_filter_service import filter_medicines_by_context
        filtered_meds = filter_medicines_by_context(
            [r["medicine"] for r in rag_results],
            patient_context
        )
        filtered_ids = {m.id for m in filtered_meds}
        original_count = len(rag_results)
        rag_results = [r for r in rag_results if r["medicine"].id in filtered_ids]
        logger.info(f"   ✅ Filtered {original_count} -> {len(rag_results)} results by context")
    
    # Store all RAG results (convert Medicine to MedicineResponse)
    for rag_result in rag_results:
        med = rag_result["medicine"]
        medicine_results.append(MedicineResponse(**med.model_dump()))
        rag_results_by_id[med.id] = rag_result
    
    query_lower = query_text.lower()
    
    # 1. Handle AI-extracted medicines (exact matches)
    logger.info("   Step 1: Matching AI-extracted medicines...")
    for ai_extracted_name in medicines:
        logger.info(f"      Matching: '{ai_extracted_name}'")
        matched_meds = []
        
        for rag_result in rag_results:
            med = rag_result["medicine"]
            if med.name.lower() == ai_extracted_name.lower() or \
               (med.generic_name and med.generic_name.lower() == ai_extracted_name.lower()):
                matched_meds.append((med, rag_result))
                logger.debug(f"         ✅ Found exact match in RAG: {med.name} ({med.dosage or 'N/A'})")
        
        if matched_meds:
            # Score and sort by relevance
            logger.info(f"         Scoring {len(matched_meds)} matches...")
            scored_matches = []
            for med, rag_result in matched_meds:
                score = score_medicine_relevance(med, rag_result, query_lower, ai_extracted_name, patient_context)
                scored_matches.append((med, rag_result, score))
                logger.debug(f"            {med.name}: relevance score {score:.3f}")
            
            scored_matches.sort(key=lambda x: x[2], reverse=True)
            logger.info(f"         ✅ Found {len(scored_matches)} exact matches, sorted by relevance")
            
            # Create attribution for all exact matches
            for med, rag_result, relevance_score in scored_matches:
                # Calculate string-based match confidence (exact match = 1.0)
                match_confidence, match_type = calculate_match(ai_extracted_name, med)
                # Get semantic similarity from RAG (separate metric, can be lower)
                similarity_score = rag_result.get("similarity")
                
                # Keep confidence and similarity separate - don't mix them
                # Confidence = string matching (exact name match = 100%)
                # Similarity = semantic embedding similarity (can be lower even for exact matches)
                
                match_reason = f"Exact match for '{ai_extracted_name}'"
                if med.dosage:
                    match_reason += f" - {med.dosage}"
                if med.brand_name:
                    match_reason += f" ({med.brand_name})"
                if med.indications and any(word in query_lower for word in med.indications.lower().split()):
                    match_reason += f" - Best match for your condition"
                
                med_response = MedicineResponse(**med.model_dump())
                source_attribution.append(SourceMatch(
                    query_term=ai_extracted_name,
                    database_match=med_response,
                    match_confidence=match_confidence,  # String-based confidence (1.0 for exact)
                    match_type=match_type,
                    match_reason=match_reason,
                    similarity_score=float(similarity_score) if similarity_score else None  # Semantic similarity (separate)
                ))
                # Add to medicine_results if not already there
                if med.id not in [m.id for m in medicine_results]:
                    medicine_results.append(med_response)
        else:
            # Try traditional DB search as fallback
            logger.info(f"    ⚠️ No match in RAG, trying traditional DB search...")
            db_results = await db_service.search_medicine(ai_extracted_name)
            if db_results:
                best_match = db_results[0]
                match_confidence, match_type = calculate_match(ai_extracted_name, best_match)
                source_attribution.append(SourceMatch(
                    query_term=ai_extracted_name,
                    database_match=MedicineResponse(**best_match.model_dump()),
                    match_confidence=match_confidence,
                    match_type=match_type,
                    match_reason=f"Keyword match for '{ai_extracted_name}'"
                ))
                if best_match.id not in [m.id for m in medicine_results]:
                    medicine_results.append(MedicineResponse(**best_match.model_dump()))
            else:
                source_attribution.append(SourceMatch(
                    query_term=ai_extracted_name,
                    database_match=None,
                    match_confidence=0.0,
                    match_type="no_match",
                    match_reason=f"No match found in database for '{ai_extracted_name}'"
                ))
    
    # 2. Add attribution for other RAG results (semantic matches)
    logger.info("   Step 2: Adding semantic matches from RAG...")
    attributed_medicine_ids = {match.database_match.id for match in source_attribution if match.database_match}
    logger.debug(f"      Already attributed: {len(attributed_medicine_ids)} medicines")
    
    semantic_count = 0
    for rag_result in rag_results:
        med = rag_result["medicine"]
        if med.id in attributed_medicine_ids:
            continue
        
        match_type = rag_result.get("match_type", "semantic")
        similarity_score = rag_result.get("similarity")
        rrf_score = rag_result.get("score")
        
        if similarity_score is not None:
            match_confidence = float(similarity_score)
        elif rrf_score is not None:
            match_confidence = float(rrf_score)
        else:
            logger.warning(f"         ⚠️  No similarity or RRF score for {med.name}, skipping")
            continue
        
        semantic_count += 1
        
        # Build match reason
        if match_type == "semantic":
            if similarity_score is not None:
                match_reason = f"Semantic similarity to query '{search_query}' (similarity: {similarity_score:.3f})"
            else:
                match_reason = f"Semantic match for query '{search_query}' (RRF score: {rrf_score:.3f})"
            if med.indications:
                match_reason += f" - Indicated for: {med.indications[:100]}"
        elif match_type == "keyword":
            match_reason = f"Keyword match for query '{search_query}'"
            if rrf_score is not None:
                match_reason += f" (RRF score: {rrf_score:.3f})"
        else:
            match_reason = f"Match for query '{search_query}'"
        
        source_attribution.append(SourceMatch(
            query_term=search_query,
            database_match=MedicineResponse(**med.model_dump()),
            match_confidence=match_confidence,
            match_type=match_type,
            match_reason=match_reason,
            similarity_score=float(similarity_score) if similarity_score is not None else None
        ))
    
    logger.info(f"      ✅ Added {semantic_count} semantic matches")
    
    # Sort by confidence
    logger.info("   Step 3: Sorting attributions by confidence...")
    source_attribution.sort(key=lambda x: x.match_confidence, reverse=True)
    logger.info(f"      ✅ Sorted {len(source_attribution)} attributions")
    
    # Filter exact matches if present
    logger.info("   Step 4: Processing exact matches...")
    exact_matches_attribution = [
        attr for attr in source_attribution 
        if attr.match_type == "exact" and attr.match_confidence >= 1.0
    ]
    
    if exact_matches_attribution:
        if len(exact_matches_attribution) > 1:
            logger.info(f"      📋 Multiple variants found - showing all {len(exact_matches_attribution)} variants")
            medicine_results = [attr.database_match for attr in exact_matches_attribution if attr.database_match]
            source_attribution = exact_matches_attribution
            # Sort medicine_results to match source_attribution order
            medicine_id_to_attr = {attr.database_match.id: attr for attr in source_attribution if attr.database_match}
            medicine_results.sort(
                key=lambda m: medicine_id_to_attr.get(m.id, source_attribution[-1]).match_confidence if m else 0, 
                reverse=True
            )
        else:
            logger.info(f"      ✅ Single exact match - showing only exact match")
            medicine_results = [attr.database_match for attr in exact_matches_attribution if attr.database_match]
            source_attribution = exact_matches_attribution
    
    logger.info("=" * 80)
    logger.info(f"✅ [ATTRIBUTION] Source attribution complete:")
    logger.info(f"   Medicines: {len(medicine_results)}")
    logger.info(f"   Attributions: {len(source_attribution)}")
    logger.info(f"   Exact matches: {sum(1 for a in source_attribution if a.match_type == 'exact')}")
    logger.info(f"   Semantic matches: {sum(1 for a in source_attribution if a.match_type == 'semantic')}")
    logger.info(f"   Keyword matches: {sum(1 for a in source_attribution if a.match_type == 'keyword')}")
    logger.info("=" * 80)
    
    return medicine_results, source_attribution

