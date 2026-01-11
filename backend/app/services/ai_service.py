"""
AI service for processing text and images.
Production-grade AI engineering with model selection, caching, and monitoring.
"""

from openai import OpenAI
from app.config import settings
import base64
import json
import hashlib
import time
from typing import Dict, List, Optional, Tuple
from functools import lru_cache
import logging

logger = logging.getLogger(__name__)

class AIService:
    def __init__(self):
        logger.info("🔧 [AI_INIT] Initializing AI Service...")
        self.client = OpenAI(api_key=settings.OPENAI_API_KEY) if settings.OPENAI_API_KEY else None
        if self.client:
            logger.info("   ✅ OpenAI client initialized")
        else:
            logger.warning("   ⚠️  No OpenAI API key - will use fallback extraction")
        
        self.model_stats = {
            "gpt-4o-mini": {"calls": 0, "tokens": 0, "cost": 0.0},
            "gpt-4-turbo": {"calls": 0, "tokens": 0, "cost": 0.0},
            "gpt-3.5-turbo": {"calls": 0, "tokens": 0, "cost": 0.0},
            "gpt-4o": {"calls": 0, "tokens": 0, "cost": 0.0}  # Updated: gpt-4o supports vision
        }
        # Model pricing (as of 2024, update as needed)
        self.model_pricing = {
            "gpt-4o-mini": {"input": 0.00015, "output": 0.0006},  # per 1K tokens - very cost-effective
            "gpt-4-turbo": {"input": 0.01, "output": 0.03},
            "gpt-3.5-turbo": {"input": 0.0005, "output": 0.0015},
            "gpt-4o": {"input": 0.005, "output": 0.015}  # Updated: gpt-4o pricing (supports vision)
        }
        logger.info("   ✅ AI Service initialized")
    
    def _select_model(self, complexity: str = "medium") -> str:
        """
        Always use gpt-4o-mini for medicine extraction and intent detection.
        """
        return "gpt-4o-mini"  # Always use the same model
    
    async def process_text(self, text: str, use_cache: bool = True, conversation_history: Optional[List[Dict]] = None) -> dict:
        """
        Process text input to extract medicine names and intent.
        AI Engineering: Includes caching, model selection, and monitoring.
        """
        text_preview = text[:100] + "..." if len(text) > 100 else text
        logger.info("🤖 [AI_PROCESS_TEXT] Processing text input...")
        logger.info(f"   Text: '{text_preview}'")
        logger.info(f"   Conversation history: {len(conversation_history) if conversation_history else 0} messages")
        start_time = time.time()
        
        # Check cache first
        if use_cache:
            cached_result = self._get_cached_result(text)
            if cached_result:
                logger.info(f"   ✅ Cache hit for text query")
                return cached_result
        
        if not self.client:
            logger.warning("   ⚠️  No OpenAI client, using fallback extraction")
            # Fallback: simple keyword extraction
            result = {
                "medicines": self._extract_medicine_keywords(text),
                "confidence": 0.5,
                "model": "fallback",
                "intent": "search",
                "needs_rag": True,
                "patient_context": {
                    "age_group": None,
                    "gender": None,
                    "conditions": [],
                    "allergies": [],
                    "current_medications": [],
                    "pregnancy_status": None,
                    "contraindications": []
                }
            }
            logger.info(f"   ✅ Fallback extraction: {len(result['medicines'])} medicines")
            return result
        
        # Always use gpt-4o-mini for medicine extraction
        model = self._select_model()
        logger.info(f"   Using model: {model}")
        
        # Optimized prompt with few-shot examples and conversation context
        logger.info(f"   Building prompt with conversation history...")
        prompt = self._build_extraction_prompt(text, conversation_history)
        logger.debug(f"   Prompt length: {len(prompt)} characters")
        
        try:
            logger.info("   Calling OpenAI API...")
            api_start = time.time()
            response = self.client.chat.completions.create(
                model=model,
                messages=[
                    {"role": "system", "content": "You are a medical information extraction assistant. Always return valid JSON."},
                    {"role": "user", "content": prompt}
                ],
                temperature=0.2,  # Low temperature for deterministic extraction
                response_format={"type": "json_object"}  # Force JSON output
            )
            api_duration = time.time() - api_start
            
            result_text = response.choices[0].message.content
            tokens_used = response.usage.total_tokens
            
            logger.info(f"   ✅ API call completed (took {api_duration:.3f}s, {tokens_used} tokens)")
            
            # Track usage
            self._track_usage(model, tokens_used)
            
            # Parse JSON response
            try:
                result = json.loads(result_text)
                result["model"] = model
                result["tokens_used"] = tokens_used
                result["latency_ms"] = (time.time() - start_time) * 1000
                
                # Ensure required fields exist
                if "intent" not in result:
                    result["intent"] = "search"
                if "needs_rag" not in result:
                    result["needs_rag"] = True
                
                # Ensure patient_context exists with default structure
                if "patient_context" not in result:
                    result["patient_context"] = {
                        "age_group": None,
                        "gender": None,
                        "conditions": [],
                        "allergies": [],
                        "current_medications": [],
                        "pregnancy_status": None,
                        "contraindications": []
                    }
                
                logger.info(f"   ✅ Extracted: {len(result.get('medicines', []))} medicines, intent: {result.get('intent')}, needs_rag: {result.get('needs_rag')}")
                logger.debug(f"   Patient context: {result.get('patient_context')}")
                
            except json.JSONDecodeError as e:
                logger.warning(f"   ⚠️  JSON parsing failed: {str(e)}, using fallback")
                result = {
                    "medicines": self._extract_medicine_keywords(text),
                    "confidence": 0.7,
                    "intent": "search",
                    "needs_rag": True,
                    "model": model + "_fallback",
                    "patient_context": {
                        "age_group": None,
                        "gender": None,
                        "conditions": [],
                        "allergies": [],
                        "current_medications": [],
                        "pregnancy_status": None,
                        "contraindications": []
                    }
                }
            
            # Cache result
            if use_cache:
                self._cache_result(text, result)
            
            total_duration = time.time() - start_time
            logger.info(f"   ✅ Text processing complete (total: {total_duration:.3f}s)")
            return result
            
        except Exception as e:
            logger.error(f"Error in AI processing: {str(e)}")
            # Fallback on error
            return {
                "medicines": self._extract_medicine_keywords(text),
                "confidence": 0.5,
                "model": "error_fallback",
                "error": str(e),
                "patient_context": {
                    "age_group": None,
                    "gender": None,
                    "conditions": [],
                    "allergies": [],
                    "current_medications": [],
                    "pregnancy_status": None,
                    "contraindications": []
                }
            }
    
    def _build_extraction_prompt(self, text: str, conversation_history: Optional[List[Dict]] = None) -> str:
        """
        Build optimized prompt with few-shot examples.
        AI Engineering: Prompt optimization for better accuracy.
        Includes conversation history for context-aware extraction.
        """
        base_prompt = """You are a medical information extraction assistant. Extract the following from the user's query:
1. Medicine names (generic and brand names) - CRITICAL: Only extract medicines that the USER explicitly mentions in their CURRENT query
   - Extract medicine names EXACTLY as the user wrote them - do NOT correct typos or spelling
   - Do NOT extract medicines from assistant responses unless the user explicitly asks about them (e.g., "tell me more about that medicine", "which of these two")
   - Do NOT extract medicines from previous conversation unless the user explicitly references them (e.g., "these", "both", "that medicine")
   - If user only types a single medicine name (even with typos like "nitroglycrin"), extract ONLY that medicine
2. Dosage information (if mentioned)
3. User intent (search, information, dosage_query, interaction_check, comparison, follow_up_question, general_question, correction)
4. Whether the query needs database lookup (needs_rag: true/false)
5. Patient context - extract CUMULATIVE patient information from ENTIRE conversation:
   - age_group: "adult" | "child" | "infant" | "elderly" | null (extract from ALL messages, not just current)
   - gender: "male" | "female" | null (extract from ALL messages)
   - conditions: array of ALL medical conditions mentioned in ENTIRE conversation (e.g., ["fever", "diabetes"])
   - allergies: array of ALL allergies mentioned in ENTIRE conversation (e.g., ["aspirin", "penicillin"])
     IMPORTANT: Only extract as allergy if user explicitly states they are allergic. Do NOT add medicines to allergies just because they are mentioned.
   - current_medications: array of ALL medications user is currently taking (from ENTIRE conversation)
   - pregnancy_status: "pregnant" | "not_pregnant" | null (extract from ALL messages)
   - contraindications: array of ALL contraindications mentioned (e.g., ["liver_disease"])

IMPORTANT: 
- Extract patient context from the ENTIRE conversation history, not just the current query
- Build CUMULATIVE context - include information from previous messages too
- Extract medicine names EXACTLY as written - do NOT correct spelling or typos
- ONLY extract medicines that the USER explicitly mentions in their CURRENT query
- If user asks "which of these", "between X and Y", "compare", etc. - extract BOTH medicines mentioned by the USER
- If user refers to previous conversation with vague terms (e.g., "these two", "the medicines you mentioned"), ONLY extract if the user explicitly names them in the current query
- If user asks general questions without specific medicine names, set needs_rag: false
- If user asks about symptoms/conditions, set needs_rag: true (to find relevant medicines)
- If user corrects previous information (e.g., "but I'm an adult", "actually I have diabetes"), classify intent as "correction" and extract the correction in patient_context
- Extract ALL patient information mentioned, even if it seems minor
- For allergies: Only mark as allergy if user explicitly says "allergic to X", "allergy to X", "can't take X", etc. Do NOT mark medicines as allergies just because they are mentioned in the conversation.

Examples:

Input: "I need information about Paracetamol 500mg tablets"
Output: {"medicines": ["Paracetamol"], "dosage": "500mg", "form": "tablet", "intent": "information", "needs_rag": true, "confidence": 0.95}

Input: "What are the side effects of taking Ibuprofen with Aspirin?"
Output: {"medicines": ["Ibuprofen", "Aspirin"], "intent": "interaction_check", "needs_rag": true, "confidence": 0.98}

Input: "Can you tell me about Metformin?"
Output: {"medicines": ["Metformin"], "intent": "information", "needs_rag": true, "confidence": 0.90}

Input: "I have fever"
Output: {"medicines": [], "intent": "search", "needs_rag": true, "confidence": 0.85, "patient_context": {"conditions": ["fever"], "age_group": null, "gender": null, "allergies": [], "current_medications": [], "pregnancy_status": null, "contraindications": []}}

Input: "but im an adult"
Output: {"medicines": [], "intent": "correction", "needs_rag": false, "confidence": 0.90, "patient_context": {"age_group": "adult", "conditions": [], "gender": null, "allergies": [], "current_medications": [], "pregnancy_status": null, "contraindications": []}}

Input: "i have diabetes and im allergic to aspirin"
Output: {"medicines": [], "intent": "search", "needs_rag": true, "confidence": 0.88, "patient_context": {"conditions": ["diabetes"], "age_group": null, "gender": null, "allergies": ["aspirin"], "current_medications": [], "pregnancy_status": null, "contraindications": []}}

Input: "Which of these two should I take?"
Output: {"medicines": [], "intent": "comparison", "needs_rag": false, "confidence": 0.80, "note": "Extract medicines from conversation context"}

Input: "Tell me more about it"
Output: {"medicines": [], "intent": "follow_up_question", "needs_rag": false, "confidence": 0.75, "note": "Answer from conversation context"}

Input: "what is ibuprufen"
Output: {"medicines": ["ibuprufen"], "intent": "information", "needs_rag": true, "confidence": 0.90, "note": "Extract exactly as written - database will handle fuzzy matching"}

Input: "nitroglycrin"
Output: {"medicines": ["nitroglycrin"], "intent": "information", "needs_rag": true, "confidence": 0.95, "note": "Extract ONLY the medicine the user typed, even if it's a typo. Do NOT extract other medicines from conversation history."}

Input: "I have chest pain" (after assistant mentioned Amlodipine in previous response)
Output: {"medicines": [], "intent": "search", "needs_rag": true, "confidence": 0.85, "patient_context": {"conditions": ["chest pain"], "age_group": null, "gender": null, "allergies": [], "current_medications": [], "pregnancy_status": null, "contraindications": []}, "note": "Do NOT extract Amlodipine - user did not mention it in current query"}"""
        
        # Add conversation context if available
        if conversation_history and len(conversation_history) > 0:
            context_lines = []
            medicines_mentioned = []
            for msg in conversation_history[-10:]:  # Last 10 messages for context
                role = msg.get("role", "user")
                content = msg.get("content", "")
                if content:
                    context_lines.append(f"{role.capitalize()}: {content}")
                    # Extract medicines from assistant responses
                    if role == "assistant":
                        # Look for medicine names in the response
                        import re
                        # Common medicine patterns
                        med_pattern = r'\b(Paracetamol|Ibuprofen|Aspirin|Metformin|Codeine|Morphine|Tramadol|Diclofenac|Naproxen|Amitriptyline|Nitroglycerin|Pregabalin)\b'
                        found = re.findall(med_pattern, content, re.IGNORECASE)
                        medicines_mentioned.extend([m.capitalize() for m in found])
            
            if context_lines:
                base_prompt += "\n\nPrevious conversation context:\n" + "\n".join(context_lines)
                base_prompt += "\n\nCRITICAL: Extract patient context (age, conditions, allergies, etc.) from BOTH the current query AND the conversation history above."
                base_prompt += "\nBuild a CUMULATIVE patient context that includes all information from the entire conversation."
                base_prompt += "\nFor example, if the user said 'I have fever' earlier and now says 'but im an adult', the patient_context should include BOTH conditions: ['fever'] AND age_group: 'adult'."
                if medicines_mentioned:
                    unique_meds = list(set(medicines_mentioned))
                    base_prompt += f"\n\nMedicines mentioned in previous assistant responses: {', '.join(unique_meds)}"
                    base_prompt += "\n\nIMPORTANT: Do NOT extract these medicines unless the user explicitly asks about them in the current query."
                    base_prompt += "\nOnly extract medicines if the user explicitly names them (e.g., 'tell me about Amlodipine') or uses clear references (e.g., 'which of these two' when comparing specific medicines)."
                    base_prompt += "\nIf the user only types a single medicine name (even with typos), extract ONLY that medicine, not medicines from previous responses."
                base_prompt += "\n\nUse the conversation context ONLY to understand vague references like 'these two', 'which one', etc., but ONLY if the user explicitly references them."
        
        base_prompt += f"\n\nNow extract from this input:\nInput: \"{text}\"\n\nReturn ONLY valid JSON, no additional text."
        
        return base_prompt
    
    def _track_usage(self, model: str, tokens: int):
        """Track model usage for monitoring and cost analysis."""
        if model in self.model_stats:
            self.model_stats[model]["calls"] += 1
            self.model_stats[model]["tokens"] += tokens
            # Calculate cost (approximate)
            pricing = self.model_pricing.get(model, {"input": 0.01, "output": 0.03})
            # Assume 70% input, 30% output tokens
            cost = (tokens * 0.7 * pricing["input"] + tokens * 0.3 * pricing["output"]) / 1000
            self.model_stats[model]["cost"] += cost
    
    @lru_cache(maxsize=1000)
    def _get_cached_result(self, text: str) -> Optional[dict]:
        """Get cached result (simplified - use Redis in production)."""
        return None
    
    def _cache_result(self, text: str, result: dict):
        """Cache result (simplified - use Redis in production)."""
        pass
    
    async def process_image(
        self, 
        image_base64: str, 
        image_type: str,
        conversation_history: Optional[List[Dict]] = None,
        use_hybrid: bool = True
    ) -> dict:
        """
        Process image/PDF to extract medicine information.
        AI Engineering: Hybrid approach (OCR + Vision) for cost optimization.
        """
        start_time = time.time()
        
        if not self.client:
            return {
                "text": "",
                "medicines": [],
                "confidence": 0.3,
                "model": "no_client"
            }
        
        try:
            # Hybrid approach: Try OCR first for typed text (cheaper)
            if use_hybrid and image_type != "pdf":
                try:
                    logger.info("🔍 Attempting OCR extraction first (hybrid approach)...")
                    from app.services.ocr_service import OCRService
                    ocr_service = OCRService()
                    image_data = base64.b64decode(image_base64)
                    ocr_text = await ocr_service.extract_text(image_data)
                    logger.info(f"📝 OCR extracted {len(ocr_text.strip())} characters")
                    
                    # If OCR extracted substantial text, use text model (cheaper)
                    if len(ocr_text.strip()) > 20:
                        logger.info("✅ Using OCR + text model (hybrid approach) - cheaper option")
                        text_result = await self.process_text(ocr_text, conversation_history=conversation_history)
                        return {
                            **text_result,
                            "extracted_text": ocr_text,
                            "method": "ocr_hybrid"
                        }
                    else:
                        logger.info(f"⚠️ OCR extracted only {len(ocr_text.strip())} characters (< 20), falling back to vision model")
                except Exception as e:
                    logger.warning(f"❌ OCR failed, falling back to vision: {str(e)}")
            elif image_type == "pdf":
                logger.info("📄 PDF detected, skipping OCR and using vision model directly")
            else:
                logger.info("🔍 OCR disabled (use_hybrid=False), using vision model directly")
            
            # Use vision model for complex images or when OCR fails
            logger.info("👁️ Using GPT-4o vision model for image analysis...")
            prompt = self._build_vision_prompt(image_type, conversation_history)
            
            response = self.client.chat.completions.create(
                model="gpt-4o",  # gpt-4-vision-preview is deprecated
                messages=[
                    {
                        "role": "system",
                        "content": "You are a medical information extraction assistant. Always return valid JSON."
                    },
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": prompt},
                            {
                                "type": "image_url",
                                "image_url": {
                                    "url": f"data:image/jpeg;base64,{image_base64}",
                                    "detail": "high"  # Use "low" for cost optimization
                                }
                            }
                        ]
                    }
                ],
                max_tokens=2000,  # Increased for patient context
                temperature=0.2,
                response_format={"type": "json_object"}  # Force JSON output
            )
            
            result_text = response.choices[0].message.content
            tokens_used = response.usage.total_tokens
            
            # Track usage
            self._track_usage("gpt-4o", tokens_used)
            
            # Try to extract JSON from response
            try:
                result = json.loads(result_text)
                # Ensure patient_context exists with default structure
                if "patient_context" not in result:
                    result["patient_context"] = {
                        "age_group": None,
                        "gender": None,
                        "conditions": [],
                        "allergies": [],
                        "current_medications": [],
                        "pregnancy_status": None,
                        "contraindications": []
                    }
                # Map "text" to "extracted_text" if present
                if "text" in result and "extracted_text" not in result:
                    result["extracted_text"] = result.get("text", "")
            except json.JSONDecodeError:
                # Fallback: extract medicine keywords from text
                logger.warning(f"Vision JSON parsing failed, using fallback")
                result = {
                    "text": result_text,
                    "extracted_text": result_text,
                    "medicines": self._extract_medicine_keywords(result_text),
                    "intent": "search",
                    "needs_rag": True,
                    "confidence": 0.7,
                    "patient_context": {
                        "age_group": None,
                        "gender": None,
                        "conditions": [],
                        "allergies": [],
                        "current_medications": [],
                        "pregnancy_status": None,
                        "contraindications": []
                    }
                }
            
            result["model"] = "gpt-4o"
            result["tokens_used"] = tokens_used
            result["latency_ms"] = (time.time() - start_time) * 1000
            result["method"] = "vision_only"
            
            logger.info(f"✅ Vision model processing complete: {len(result.get('medicines', []))} medicines extracted, {tokens_used} tokens used")
            
            return result
            
        except Exception as e:
            logger.error(f"Error in image processing: {str(e)}")
            return {
                "text": "",
                "medicines": [],
                "confidence": 0.3,
                "model": "error_fallback",
                "error": str(e)
            }
    
    def _build_vision_prompt(self, image_type: str, conversation_history: Optional[List[Dict]] = None) -> str:
        """Build optimized prompt for vision model - matches text extraction format."""
        base_prompt = """Analyze this medical prescription/image and extract the following:

1. Medicine names (generic and brand names) - extract ALL mentioned medicines
2. Dosage information (if mentioned)
3. User intent (search, information, dosage_query, interaction_check, comparison, follow_up_question, general_question, correction)
4. Whether the query needs database lookup (needs_rag: true/false)
5. Patient context - extract ANY relevant patient information visible in the image:
   - age_group: "adult" | "child" | "infant" | "elderly" | null
   - gender: "male" | "female" | null
   - conditions: array of medical conditions mentioned (e.g., ["fever", "diabetes"])
   - allergies: array of allergies mentioned (e.g., ["aspirin", "penicillin"])
   - current_medications: array of medications visible in the prescription
   - pregnancy_status: "pregnant" | "not_pregnant" | null
   - contraindications: array of contraindications mentioned (e.g., ["liver_disease"])

IMPORTANT:
- Extract patient context from the ENTIRE conversation history (if provided) AND what's visible in the image
- Build CUMULATIVE context - include information from previous messages too
- Only mark medicines as allergies if explicitly stated (e.g., "allergic to X", "allergy to X")
- Extract ALL patient information visible, even if it seems minor

Return structured JSON matching this format:
{
  "medicines": ["Medicine1", "Medicine2"],
  "intent": "search",
  "needs_rag": true,
  "confidence": 0.0-1.0,
  "patient_context": {
    "age_group": null,
    "gender": null,
    "conditions": [],
    "allergies": [],
    "current_medications": [],
    "pregnancy_status": null,
    "contraindications": []
  },
  "text": "Extracted text from image"
}"""
        
        # Add conversation context if available
        if conversation_history and len(conversation_history) > 0:
            context_lines = []
            for msg in conversation_history[-10:]:  # Last 10 messages for context
                role = msg.get("role", "user")
                content = msg.get("content", "")
                if content:
                    context_lines.append(f"{role.capitalize()}: {content}")
            
            if context_lines:
                base_prompt += "\n\nPrevious conversation context:\n" + "\n".join(context_lines)
                base_prompt += "\n\nCRITICAL: Extract patient context from BOTH the image AND the conversation history above."
                base_prompt += "\nBuild a CUMULATIVE patient context that includes all information from the entire conversation."
        
        return base_prompt
    
    def get_usage_stats(self) -> dict:
        """Get model usage statistics for monitoring."""
        return self.model_stats
    
    def _extract_medicine_keywords(self, text: str) -> list:
        """
        Simple keyword extraction fallback.
        This is a basic implementation - should be improved.
        """
        # Common medicine keywords (this is a very basic implementation)
        common_medicines = [
            "paracetamol", "acetaminophen", "ibuprofen", "aspirin",
            "amoxicillin", "metformin", "atorvastatin", "omeprazole"
        ]
        
        text_lower = text.lower()
        found = []
        for med in common_medicines:
            if med in text_lower:
                found.append(med)
        
        return found

