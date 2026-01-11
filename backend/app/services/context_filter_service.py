"""
Service for filtering and scoring medicines based on patient context.
"""

import logging
from typing import List, Dict, Any, Optional
from app.models.medicine import Medicine

logger = logging.getLogger(__name__)


def filter_medicines_by_context(
    medicines: List[Medicine],
    patient_context: Dict[str, Any]
) -> List[Medicine]:
    """
    Filter out medicines that are inappropriate based on ANY context.
    """
    logger.info("🔍 [CONTEXT_FILTER] Filtering medicines by patient context...")
    logger.info(f"   Input: {len(medicines)} medicines")
    
    if not patient_context:
        logger.info("   ⚠️  No patient context provided, returning all medicines")
        return medicines
    
    logger.debug(f"   Context: age_group={patient_context.get('age_group')}, conditions={len(patient_context.get('conditions', []))}, allergies={len(patient_context.get('allergies', []))}")
    
    filtered = []
    filtered_out = []
    
    for med in medicines:
        if _is_context_appropriate(med, patient_context):
            filtered.append(med)
            logger.debug(f"      ✅ {med.name} - context appropriate")
        else:
            filtered_out.append(med.name)
            logger.info(f"      ❌ Filtered out {med.name} - context inappropriate")
    
    logger.info(f"   ✅ Filtered {len(medicines)} -> {len(filtered)} medicines")
    if filtered_out:
        logger.info(f"   🗑️  Filtered out: {', '.join(filtered_out)}")
    
    return filtered


def _is_context_appropriate(med: Medicine, patient_context: Dict[str, Any]) -> bool:
    """
    Check if medicine is appropriate for patient context.
    Returns False if medicine should be filtered out.
    """
    med_text = f"{med.indications or ''} {med.brand_name or ''} {med.form or ''} {med.contraindications or ''}".lower()
    
    # Check age appropriateness
    age_group = patient_context.get("age_group")
    if age_group == "adult":
        # Filter out children's medicines for adults
        if any(word in med_text for word in ["children", "pediatric", "infant", "baby", "child", "kids"]):
            logger.debug(f"         ❌ Age mismatch: adult patient, children's medicine")
            return False
    elif age_group == "child":
        # Filter out adult-only medicines for children
        if "adult only" in med_text or "not for children" in med_text:
            logger.debug(f"         ❌ Age mismatch: child patient, adult-only medicine")
            return False
    elif age_group == "infant":
        # Only infant-appropriate medicines
        if "children" in med_text and "infant" not in med_text and "baby" not in med_text:
            logger.debug(f"         ❌ Age mismatch: infant patient, children's medicine")
            return False
    
    # Check allergies
    allergies = patient_context.get("allergies", [])
    for allergy in allergies:
        if allergy in med_text or allergy in (med.name or "").lower():
            logger.info(f"         ⚠️  Medicine contains allergen: {allergy}")
            return False
    
    # Check contraindications
    patient_contraindications = patient_context.get("contraindications", [])
    med_contraindications = (med.contraindications or "").lower()
    
    for patient_contra in patient_contraindications:
        # Map patient contraindications to medicine contraindication keywords
        contra_keywords = {
            "liver_disease": ["liver", "hepatic"],
            "kidney_disease": ["kidney", "renal"],
            "heart_disease": ["heart", "cardiac"],
            "pregnancy": ["pregnant", "pregnancy"]
        }
        
        keywords = contra_keywords.get(patient_contra, [patient_contra])
        if any(keyword in med_contraindications for keyword in keywords):
            logger.info(f"         ⚠️  Medicine contraindicated for: {patient_contra}")
            return False
    
    # Check pregnancy status
    pregnancy_status = patient_context.get("pregnancy_status")
    if pregnancy_status == "pregnant":
        # Filter out medicines unsafe for pregnancy
        if "pregnancy" in med_contraindications or "pregnant" in med_contraindications:
            logger.debug(f"         ❌ Unsafe for pregnancy")
            return False
        # Also check for common pregnancy warnings
        if any(word in med_text for word in ["not safe during pregnancy", "avoid in pregnancy"]):
            logger.debug(f"         ❌ Pregnancy warning found")
            return False
    
    return True


def score_medicine_by_context(
    med: Medicine,
    patient_context: Dict[str, Any]
) -> float:
    """
    Score medicine based on context relevance.
    Returns penalty score (negative = bad match, positive = good match).
    """
    logger.debug(f"📊 [CONTEXT_SCORE] Scoring {med.name} by context...")
    
    if not patient_context:
        logger.debug("   ⚠️  No context, returning neutral score")
        return 0.0
    
    score = 0.0
    med_text = f"{med.indications or ''} {med.brand_name or ''} {med.form or ''}".lower()
    med_contraindications = (med.contraindications or "").lower()
    
    # Age appropriateness scoring
    age_group = patient_context.get("age_group")
    if age_group == "adult":
        if any(word in med_text for word in ["children", "pediatric", "infant", "baby"]):
            score -= 2.0  # Heavy penalty
            logger.debug(f"      -2.0: Age mismatch (adult/children's medicine)")
    elif age_group == "child":
        if "adult only" in med_text:
            score -= 2.0
            logger.debug(f"      -2.0: Age mismatch (child/adult-only)")
        elif any(word in med_text for word in ["children", "pediatric"]):
            score += 0.3  # Bonus for children's medicines
            logger.debug(f"      +0.3: Age appropriate (children's medicine)")
    
    # Condition matching bonus
    patient_conditions = patient_context.get("conditions", [])
    if med.indications:
        indications_lower = med.indications.lower()
        for condition in patient_conditions:
            if condition in indications_lower:
                score += 0.5  # Bonus for matching condition
                logger.debug(f"      +0.5: Condition match ({condition})")
    
    # Allergy penalty
    allergies = patient_context.get("allergies", [])
    for allergy in allergies:
        if allergy in med_text or allergy in (med.name or "").lower():
            score -= 3.0  # Very heavy penalty for allergies
            logger.debug(f"      -3.0: Allergy match ({allergy})")
    
    # Contraindication penalty
    patient_contraindications = patient_context.get("contraindications", [])
    for patient_contra in patient_contraindications:
        contra_keywords = {
            "liver_disease": ["liver", "hepatic"],
            "kidney_disease": ["kidney", "renal"],
            "heart_disease": ["heart", "cardiac"],
            "pregnancy": ["pregnant", "pregnancy"]
        }
        keywords = contra_keywords.get(patient_contra, [patient_contra])
        if any(keyword in med_contraindications for keyword in keywords):
            score -= 2.5  # Heavy penalty for contraindications
            logger.debug(f"      -2.5: Contraindication match ({patient_contra})")
    
    # Pregnancy safety
    pregnancy_status = patient_context.get("pregnancy_status")
    if pregnancy_status == "pregnant":
        if "pregnancy" in med_contraindications or "pregnant" in med_contraindications:
            score -= 3.0
            logger.debug(f"      -3.0: Unsafe for pregnancy")
        elif "safe during pregnancy" in med_text or "pregnancy safe" in med_text:
            score += 0.5  # Bonus for pregnancy-safe medicines
            logger.debug(f"      +0.5: Pregnancy-safe medicine")
    
    logger.debug(f"   ✅ Final context score: {score:.2f}")
    return score

