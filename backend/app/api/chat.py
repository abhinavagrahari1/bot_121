"""
Chat API endpoint with support for multiple search types, intent detection, and grounding.
"""

from fastapi import APIRouter, HTTPException
import logging
import uuid
import time
from typing import List, Dict
from app.api.schemas import ChatRequest, ChatResponse, MedicineResponse
from app.services.ai_service import AIService
from app.services.db_service import DatabaseService
from app.services.rag_service import RAGService
from app.services.conversation_service import conversation_service
from app.services.attribution_service import build_source_attribution
from app.services.response_service import generate_response
from app.services.confidence_service import calculate_computed_confidence
from app.services.context_service import extract_patient_context, merge_context

logger = logging.getLogger(__name__)
router = APIRouter()


@router.post("/chat", response_model=ChatResponse)
async def chat_endpoint(request: ChatRequest):
    """Main chat endpoint that processes text and/or image inputs with intent detection and grounding."""
    start_time = time.time()
    
    try:
        logger.info("=" * 80)
        logger.info(f"📥 [CHAT REQUEST] Received chat request")
        logger.info(f"   Has Message: {bool(request.message)}")
        logger.info(f"   Has Image: {bool(request.image)}")
        logger.info(f"   Search Type: {request.search_type}")
        if request.message:
            logger.info(f"   Query Text: '{request.message[:100]}{'...' if len(request.message) > 100 else ''}'")
        logger.info("-" * 80)
        
        # Validate request
        if not request.message and not request.image:
            logger.warning("⚠️  [VALIDATION] Request rejected: Neither message nor image provided")
            raise HTTPException(status_code=400, detail="Either message or image must be provided")
        
        # Handle conversation ID
        conversation_id = request.conversation_id or str(uuid.uuid4())
        if not request.conversation_id:
            logger.info(f"🆕 [SESSION] Created NEW conversation ID: {conversation_id}")
        else:
            logger.info(f"✅ [SESSION] Using EXISTING conversation ID: {conversation_id}")
        
        # Get conversation history
        logger.info("📚 [HISTORY] Retrieving conversation history...")
        conversation_history = conversation_service.get_history(conversation_id, max_messages=20)
        logger.info(f"   ✅ Retrieved {len(conversation_history)} messages from conversation history")
        
        # Initialize services
        logger.info("🔧 [INIT] Initializing services...")
        ai_service = AIService()
        db_service = DatabaseService()
        rag_service = RAGService()
        logger.info("   ✅ Services initialized successfully")
        
        # Process input (text or image) and get AI analysis
        logger.info("🤖 [AI] Processing input with AI service...")
        extracted_text = None
        medicines = []
        user_intent = "search"
        needs_rag = True
        patient_context = {}
        
        if request.image:
            logger.info("   📷 Processing image input...")
            # Handle image processing (PDF or image)
            ai_result = await ai_service.process_image(
                request.image, 
                request.image_type or "image",
                conversation_history
            )
            # Extract text from image (OCR or vision model output)
            extracted_text = ai_result.get("extracted_text") or ai_result.get("text", "")
            medicines = ai_result.get("medicines", [])
            user_intent = ai_result.get("intent", "search")
            needs_rag = ai_result.get("needs_rag", True)
            patient_context = ai_result.get("patient_context", {})
            logger.info(f"   ✅ Image processed: {len(medicines)} medicines extracted, intent: {user_intent}")
            if extracted_text:
                logger.info(f"   📝 Extracted text length: {len(extracted_text)} characters")
        elif request.message:
            extracted_text = request.message
            logger.info("   📝 Processing text input...")
            # AI analysis: extract medicines, intent, and determine if RAG is needed
            ai_result = await ai_service.process_text(extracted_text, conversation_history=conversation_history)
            medicines = ai_result.get("medicines", [])
            user_intent = ai_result.get("intent", "search")
            needs_rag = ai_result.get("needs_rag", True)
            patient_context = ai_result.get("patient_context", {})
            logger.info(f"   ✅ Text processed: {len(medicines)} medicines extracted, intent: {user_intent}")
        
        # Merge AI-extracted context with conversation history context
        logger.info("🔄 [CONTEXT] Merging patient context...")
        patient_context = merge_context(patient_context, conversation_history)
        
        logger.info(f"🤖 [AI_ANALYSIS] Summary:")
        logger.info(f"   Medicines: {medicines}")
        logger.info(f"   Intent: {user_intent}")
        logger.info(f"   Needs RAG: {needs_rag}")
        logger.info(f"   Patient Context: age_group={patient_context.get('age_group')}, conditions={len(patient_context.get('conditions', []))}, allergies={len(patient_context.get('allergies', []))}")
        
        # Helper function to extract medicines from conversation history
        def extract_medicines_from_history(history: List[Dict]) -> List[str]:
            """Extract medicine names from conversation history (both user and assistant messages)."""
            import re
            medicines_found = set()
            # Common medicine patterns (generic and brand names) - expanded list
            med_pattern = r'\b(Paracetamol|Ibuprofen|Aspirin|Metformin|Codeine|Morphine|Tramadol|Diclofenac|Naproxen|Amitriptyline|Nitroglycerin|Pregabalin|Acetaminophen|Advil|Tylenol|Motrin|Brufen|Nurofen|Panadol|Crocin|Calpol|Amlodipine|Norvasc|Atenolol|Propranolol|Lisinopril|Enalapril|Omeprazole|Pantoprazole|Atorvastatin|Simvastatin|Warfarin|Clopidogrel)\b'
            
            # Check both user and assistant messages, prioritizing user messages
            for msg in history:
                content = msg.get("content", "")
                if content:
                    found = re.findall(med_pattern, content, re.IGNORECASE)
                    medicines_found.update([m.capitalize() for m in found])
            
            return list(medicines_found)
        
        # Smart RAG decision
        use_rag = needs_rag
        if medicines:
            use_rag = True
            logger.info(f"🧠 [RAG_DECISION] Override: Using RAG because medicines were extracted: {medicines}")
        if user_intent == "search" and not medicines:
            use_rag = True
            logger.info(f"🧠 [RAG_DECISION] Override: Using RAG for symptom/condition search")
        
        # Handle corrections: if patient context was updated, check history for previous medicines
        if user_intent == "correction":
            # Check if patient context was updated (e.g., age_group, conditions, allergies)
            context_updated = (
                patient_context.get("age_group") or
                patient_context.get("conditions") or
                patient_context.get("allergies") or
                patient_context.get("contraindications")
            )
            
            if context_updated and not medicines:
                # Extract medicines from conversation history
                history_medicines = extract_medicines_from_history(conversation_history)
                if history_medicines:
                    medicines = history_medicines
                    use_rag = True
                    logger.info(f"🧠 [RAG_DECISION] Correction with context update: Re-running RAG with medicines from history: {medicines}")
            elif medicines or any(cond in (request.message or extracted_text or "").lower() for cond in ["fever", "pain", "headache", "cough"]):
                use_rag = True
                logger.info(f"🧠 [RAG_DECISION] Override: Using RAG for correction with conditions/medicines")
        
        if user_intent in ["follow_up_question", "comparison"] and not medicines:
            if conversation_history:
                last_assistant = None
                for msg in reversed(conversation_history):
                    if msg.get("role") == "assistant":
                        last_assistant = msg.get("content", "")
                        break
                if last_assistant and any(med in last_assistant for med in ["Paracetamol", "Ibuprofen", "medicine", "medicines"]):
                    # Extract medicines from previous assistant response
                    logger.info(f"🧠 [RAG_DECISION] Comparison/follow-up detected - extracting medicines from previous response...")
                    history_medicines = extract_medicines_from_history([{"role": "assistant", "content": last_assistant}])
                    if history_medicines:
                        medicines = history_medicines
                        use_rag = True
                        logger.info(f"🧠 [RAG_DECISION] Found {len(medicines)} medicines in previous response: {medicines} - will search for them")
                    else:
                        logger.info(f"🧠 [RAG_DECISION] No medicines found in previous response, skipping RAG")
                        use_rag = False
                else:
                    use_rag = False
            else:
                use_rag = False
        
        # Perform RAG search if needed
        logger.info("🔍 [RAG] Performing search...")
        rag_results = []
        search_query = ""
        
        if use_rag:
            search_query = " ".join(medicines) if medicines else extracted_text
            logger.info(f"   Using RAG - search query: '{search_query}'")
            logger.info(f"   Search type: {request.search_type}")
            
            if medicines:
                # Search for each extracted medicine individually
                logger.info(f"   Searching for {len(medicines)} individual medicines...")
                all_rag_results = []
                for med_name in medicines:
                    logger.debug(f"      Searching for: {med_name}")
                    results = await rag_service.search(med_name, search_type=request.search_type, top_k=5)
                    all_rag_results.extend(results)
                    logger.debug(f"         Found {len(results)} results")
                
                # Also search with full query
                logger.info(f"   Searching with full query...")
                query_results = await rag_service.search(search_query, search_type=request.search_type, top_k=5)
                all_rag_results.extend(query_results)
                logger.info(f"      Found {len(query_results)} results")
                
                # Remove duplicates
                seen_ids = set()
                for result in all_rag_results:
                    med_id = result["medicine"].id
                    if med_id not in seen_ids:
                        seen_ids.add(med_id)
                        rag_results.append(result)
                logger.info(f"   ✅ After deduplication: {len(rag_results)} unique results")
            else:
                logger.info(f"   Searching with query text...")
                rag_results = await rag_service.search(search_query, search_type=request.search_type, top_k=10)
                logger.info(f"   ✅ Found {len(rag_results)} RAG results")
        else:
            logger.info(f"🧠 [RAG_DECISION] Skipping RAG - using conversation context only")
        
        # Build source attribution (GROUNDING)
        logger.info("🔗 [GROUNDING] Building source attribution...")
        medicine_results, source_attribution = await build_source_attribution(
            medicines=medicines,
            rag_results=rag_results,
            search_query=search_query,
            query_text=request.message or extracted_text or "",
            db_service=db_service,
            patient_context=patient_context
        )
        
        logger.info(f"   ✅ Source attribution built:")
        logger.info(f"      Medicines: {len(medicine_results)}")
        logger.info(f"      Attributions: {len(source_attribution)}")
        logger.info(f"      Exact matches: {sum(1 for a in source_attribution if a.match_type == 'exact')}")
        logger.info(f"      Semantic matches: {sum(1 for a in source_attribution if a.match_type == 'semantic')}")
        
        # Generate conversational response
        logger.info("💬 [RESPONSE] Generating conversational response...")
        # Convert MedicineResponse to Medicine objects for response generation
        from app.models.medicine import Medicine
        medicine_objects = []
        for med_response in medicine_results:
            # Convert MedicineResponse (Pydantic) to Medicine (database model)
            medicine_objects.append(Medicine(
                id=med_response.id,
                name=med_response.name,
                generic_name=med_response.generic_name,
                brand_name=med_response.brand_name,
                dosage=med_response.dosage,
                form=med_response.form,
                indications=med_response.indications,
                contraindications=med_response.contraindications,
                side_effects=med_response.side_effects,
                interactions=med_response.interactions,
                storage_conditions=med_response.storage_conditions
            ))
        
        query_lower = (request.message or extracted_text or search_query or "").lower()
        response_text = generate_response(
            medicine_results=medicine_objects,
            query_lower=query_lower,
            user_intent=user_intent,
            use_rag=use_rag,
            medicines=medicines,
            conversation_history=conversation_history,
            patient_context=patient_context
        )
        logger.info(f"   ✅ Response generated: '{response_text[:100]}{'...' if len(response_text) > 100 else ''}'")
        
        # Calculate confidence
        logger.info("📊 [CONFIDENCE] Calculating confidence score...")
        computed_confidence = calculate_computed_confidence(
            medicines_found=len(medicine_results),
            source_attribution=source_attribution,
            ai_extracted_count=len(medicines),
            query_text=search_query or extracted_text or "",
            rag_results=rag_results
        )
        logger.info(f"   ✅ Confidence calculated: {computed_confidence:.3f}")
        
        # Store conversation
        logger.info("💾 [CONVERSATION] Storing messages in conversation history...")
        conversation_service.add_message(conversation_id, "user", request.message or extracted_text)
        conversation_service.add_message(conversation_id, "assistant", response_text)
        logger.info("   ✅ Messages stored")
        
        # Build response
        total_duration = time.time() - start_time
        logger.info("-" * 80)
        logger.info(f"✅ [SUCCESS] Request completed successfully")
        logger.info(f"   Total Duration: {total_duration:.3f}s")
        logger.info(f"   Results Count: {len(medicine_results)}")
        logger.info(f"   Source Attributions: {len(source_attribution)}")
        logger.info(f"   Confidence: {computed_confidence:.3f}")
        logger.info(f"   Conversation ID: {conversation_id}")
        logger.info("=" * 80)
        
        return ChatResponse(
            response=response_text,
            medicines=medicine_results,
            extracted_text=extracted_text,
            confidence=computed_confidence,
            source_attribution=source_attribution,  # GROUNDING - shows how results match database
            ai_extracted_medicines=medicines,  # Intent detection results
            conversation_id=conversation_id,
            search_type=request.search_type
        )
        
    except HTTPException as e:
        duration = time.time() - start_time
        logger.warning(f"⚠️  [HTTP ERROR] Request failed with HTTP {e.status_code}")
        logger.warning(f"   Error: {e.detail}")
        logger.warning(f"   Duration: {duration:.3f}s")
        logger.warning("=" * 80)
        raise
    except Exception as e:
        duration = time.time() - start_time
        logger.error("=" * 80)
        logger.error(f"❌ [ERROR] Unexpected error in chat endpoint")
        logger.error(f"   Error Type: {type(e).__name__}")
        logger.error(f"   Error Message: {str(e)}")
        logger.error(f"   Duration: {duration:.3f}s")
        logger.error("-" * 80, exc_info=True)
        logger.error("=" * 80)
        raise HTTPException(status_code=500, detail=f"Internal server error: {str(e)}")
