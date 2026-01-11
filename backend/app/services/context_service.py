"""
Service for extracting and managing patient context from conversations.
"""

import logging
from typing import List, Dict, Any, Optional

logger = logging.getLogger(__name__)


def extract_patient_context(
    conversation_history: List[Dict],
    current_query: str
) -> Dict[str, Any]:
    """
    Return empty/default context - AI handles all extraction.
    This function is kept for compatibility but no longer does hardcoded extraction.
    All categorization is handled by the AI service.
    """
    logger.debug("📋 [CONTEXT_EXTRACT] Extracting patient context...")
    logger.debug("   ℹ️  Using AI service for extraction (this is a compatibility function)")
    
    # Return empty context - AI will extract everything
    context = {
        "age_group": None,
        "gender": None,
        "conditions": [],
        "allergies": [],
        "current_medications": [],
        "pregnancy_status": None,
        "explicit_mentions": {},
        "contraindications": []
    }
    
    logger.debug(f"   ✅ Returning empty context (AI handles extraction): {context}")
    return context


def merge_context(
    current_context: Dict[str, Any],
    conversation_history: List[Dict]
) -> Dict[str, Any]:
    """
    Merge current query context with conversation history.
    Build cumulative context (don't lose previous info).
    """
    logger.info("🔄 [CONTEXT_MERGE] Merging patient context...")
    
    # Ensure current_context has all required keys with defaults
    default_context = {
        "age_group": None,
        "gender": None,
        "conditions": [],
        "allergies": [],
        "current_medications": [],
        "pregnancy_status": None,
        "explicit_mentions": {},
        "contraindications": []
    }
    
    # Merge current_context with defaults (current_context takes precedence)
    merged = {**default_context, **current_context}
    
    # Ensure all list fields are lists
    for key in ["conditions", "allergies", "current_medications", "contraindications"]:
        if key not in merged or not isinstance(merged[key], list):
            merged[key] = []
            logger.debug(f"   ✅ Normalized {key} to empty list")
    
    # Ensure explicit_mentions is a dict
    if "explicit_mentions" not in merged or not isinstance(merged["explicit_mentions"], dict):
        merged["explicit_mentions"] = {}
        logger.debug("   ✅ Normalized explicit_mentions to empty dict")
    
    # For history merging, we rely on the AI to extract context from the current query
    # which includes conversation history in its prompt. No hardcoded extraction here.
    # The AI service already has access to conversation history and extracts context accordingly.
    
    # If we need to merge with previous AI-extracted context from history,
    # we would need to store it, but for now, we just use what the AI extracted from current query.
    # The AI's prompt includes conversation history, so it should extract cumulative context.
    
    logger.info(f"   ✅ Merged context: age_group={merged.get('age_group')}, conditions={len(merged.get('conditions', []))}, allergies={len(merged.get('allergies', []))}")
    return merged

