"""
Service for generating conversational responses based on medicine results.
"""

import logging
from typing import List, Optional, Dict, Any
from app.models.medicine import Medicine
from app.services.matching_service import find_best_match_from_indications

logger = logging.getLogger(__name__)


def generate_response(
    medicine_results: List[Medicine],
    query_lower: str,
    user_intent: str,
    use_rag: bool,
    medicines: List[str],
    conversation_history: Optional[List] = None,
    patient_context: Optional[Dict] = None
) -> str:
    """
    Generate a conversational response based on medicine results and query context.
    """
    logger.info("💬 [RESPONSE] Generating conversational response...")
    logger.info(f"   Input: {len(medicine_results)} medicines, intent: {user_intent}, query: '{query_lower[:50]}...'")
    
    # Filter medicines by context if available
    original_count = len(medicine_results)
    if patient_context:
        logger.info("   🔍 Filtering medicines by patient context...")
        from app.services.context_filter_service import filter_medicines_by_context
        medicine_results = filter_medicines_by_context(medicine_results, patient_context)
        logger.info(f"   ✅ Filtered {original_count} -> {len(medicine_results)} context-appropriate medicines")
    
    # If medicines were found, provide information about them regardless of intent
    # Only use generic response if no medicines found AND it's a general question
    if len(medicine_results) == 0:
        # Check if this is a general question/greeting (not medicine-related)
        is_general_question = user_intent in ["general_question", "greeting"] or (
            user_intent == "correction"  # Corrections without medicine context
        )
        
        if is_general_question:
            logger.info("   💬 Generating general response (no medicines found)...")
            response = _generate_general_response(query_lower)
            logger.info(f"   ✅ General response generated")
            return response
        
        logger.info("   ⚠️  No medicines found, generating empty result response")
        logger.info("   ⚠️  No medicines found, generating empty result response")
        return "I couldn't find any medicines that match your query. Could you try rephrasing or be more specific?"
    
    if len(medicine_results) == 1:
        logger.info("   💬 Generating single medicine response...")
        response = _generate_single_medicine_response(medicine_results[0], query_lower)
        logger.info(f"   ✅ Single medicine response generated")
        return response
    
    if len(medicine_results) > 1:
        logger.info(f"   💬 Generating multiple medicines response ({len(medicine_results)} medicines)...")
        response = _generate_multiple_medicines_response(medicine_results, query_lower, patient_context)
        logger.info(f"   ✅ Multiple medicines response generated")
        return response
    
    logger.warning("   ⚠️  Unexpected state, returning fallback response")
    return "I found some information, but I'm not sure how to present it. Please check the sidebar for details."


def _generate_general_response(query_lower: str) -> str:
    """Generate response for general questions/greetings."""
    if any(word in query_lower for word in ["hi", "hello", "hey", "good morning", "good afternoon"]):
        return "Hello! I'm here to help you with information about medicines and medical conditions. How can I assist you today?"
    elif any(word in query_lower for word in ["thank", "thanks"]):
        return "You're welcome! Feel free to ask if you need any more information about medicines or medical conditions."
    else:
        return "I'm here to help you with information about medicines and medical conditions. What would you like to know?"


def _generate_single_medicine_response(med: Medicine, query_lower: str) -> str:
    """Generate response for a single medicine result."""
    med_name = med.name
    
    # Extract condition from query if present
    condition = _extract_condition(query_lower)
    
    if condition:
        response = f"For {condition}, you can consider {med_name}."
        if med.dosage:
            response += f" It's typically available in {med.dosage} dosage."
        if med.brand_name:
            response += f" ({med.brand_name})"
    else:
        response = f"Here's information about {med_name}."
        if med.indications:
            response += f" It's used for {med.indications.lower()}."
    
    return response


def _generate_multiple_medicines_response(medicine_results: List[Medicine], query_lower: str, patient_context: Optional[Dict] = None) -> str:
    """Generate response for multiple medicine results."""
    med_name = medicine_results[0].name  # All should have same name
    
    # Find best match based on indications and context
    best_match, best_score = find_best_match_from_indications(medicine_results, query_lower, patient_context)
    
    # Only recommend if we found a clear match
    if best_match and best_score > 0.5:
        context_desc = _extract_context_description(query_lower, best_match)
        
        response = f"For {context_desc}, I found {len(medicine_results)} {med_name} options. "
        response += f"The most suitable is {best_match.brand_name or med_name}"
        if best_match.dosage:
            response += f" ({best_match.dosage})"
        response += "."
        
        # Add reason based on actual indications
        matching_indication = _find_matching_indication(best_match, query_lower)
        if matching_indication:
            response += f" This variant is indicated for {matching_indication.lower()}."
        
        if len(medicine_results) > 1:
            response += f" There are {len(medicine_results) - 1} other variant(s) available - check the sidebar for details."
        
        return response
    
    elif best_score > 0.1:
        # Weak match - show all options without specific recommendation
        response = f"I found {len(medicine_results)} {med_name} options: "
        med_list = []
        for med in medicine_results[:3]:
            med_desc = med.brand_name or med_name
            if med.dosage:
                med_desc += f" ({med.dosage})"
            med_list.append(med_desc)
        response += ", ".join(med_list)
        if len(medicine_results) > 3:
            response += f", and {len(medicine_results) - 3} more"
        response += ". Check the sidebar to see which one matches your specific needs based on their indications."
        return response
    
    else:
        # No clear match - be honest
        response = f"I found {len(medicine_results)} {med_name} options, but I'm not sure which one is best for your specific situation based on the available information. "
        response += "Please check the sidebar to review each variant's indications and consult with a healthcare professional to determine the most appropriate option for you."
        return response


def _extract_condition(query_lower: str) -> Optional[str]:
    """Extract condition/symptom from query."""
    condition_keywords = {
        "fever": "fever",
        "pain": "pain",
        "headache": "headache",
        "cough": "cough",
        "inflammation": "inflammation",
        "arthritis": "arthritis",
        "depression": "depression",
        "anxiety": "anxiety",
        "infection": "infection",
        "allergy": "allergy"
    }
    
    for keyword, cond in condition_keywords.items():
        if keyword in query_lower:
            return cond
    return None


def _extract_context_description(query_lower: str, best_match: Medicine) -> str:
    """Extract context description from query or medicine indications."""
    if "severe" in query_lower or "intense" in query_lower:
        return "severe pain"
    elif "minor" in query_lower or "mild" in query_lower:
        return "minor aches or mild pain"
    else:
        condition = _extract_condition(query_lower)
        if condition:
            return condition
        elif best_match.indications:
            return best_match.indications.split(",")[0].strip()
        else:
            return "your condition"


def _find_matching_indication(med: Medicine, query_lower: str) -> Optional[str]:
    """Find the part of indications that matches the query."""
    if not med.indications:
        return None
    
    query_words = set(query_lower.split())
    for word in query_words:
        if word in med.indications.lower() and len(word) > 4:
            # Find the sentence/phrase containing this word
            for part in med.indications.split(","):
                if word in part.lower():
                    return part.strip()
    return None

