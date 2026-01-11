"""
API request/response schemas.
"""

from pydantic import BaseModel
from typing import Optional, List, Literal


SearchType = Literal["openai", "clinical", "hybrid"]


class ChatRequest(BaseModel):
    message: Optional[str] = None
    image: Optional[str] = None
    image_type: Optional[str] = None
    conversation_id: Optional[str] = None
    search_type: SearchType = "openai"  # New parameter


class MedicineResponse(BaseModel):
    id: str
    name: str
    generic_name: Optional[str] = None
    brand_name: Optional[str] = None
    dosage: Optional[str] = None
    form: Optional[str] = None
    indications: Optional[str] = None
    contraindications: Optional[str] = None
    side_effects: Optional[str] = None
    interactions: Optional[str] = None
    storage_conditions: Optional[str] = None


class SourceMatch(BaseModel):
    query_term: str
    database_match: Optional[MedicineResponse] = None
    match_confidence: float
    match_type: str
    match_reason: Optional[str] = None
    similarity_score: Optional[float] = None


class ChatResponse(BaseModel):
    response: str
    medicines: List[MedicineResponse]
    extracted_text: Optional[str] = None
    confidence: float
    source_attribution: List[SourceMatch] = []
    ai_extracted_medicines: List[str] = []
    conversation_id: Optional[str] = None
    search_type: str  # Return which search type was used

