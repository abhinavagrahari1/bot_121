// TypeScript types for the application

export type SearchType = "openai" | "clinical" | "hybrid";

export interface Medicine {
  id: string;
  name: string;
  generic_name?: string;
  brand_name?: string;
  dosage?: string;
  form?: string;
  indications?: string;
  contraindications?: string;
  side_effects?: string;
  interactions?: string;
  storage_conditions?: string;
}

export interface SourceMatch {
  query_term: string;
  database_match: Medicine | null;
  match_confidence: number;
  match_type: "exact" | "generic" | "brand" | "semantic" | "keyword" | "partial" | "generic_partial" | "fuzzy" | "no_match";
  match_reason?: string;
  similarity_score?: number;
}

export interface ChatMessage {
  id: string;
  role: "user" | "assistant";
  content: string;
  timestamp: Date;
  searchType?: SearchType;
  sourceAttribution?: SourceMatch[];
  aiExtractedMedicines?: string[];
  confidence?: number;
  medicines?: Medicine[];
}

export interface ChatRequest {
  message?: string;
  image?: string;
  image_type?: "pdf" | "image";
  conversation_id?: string;
  search_type?: SearchType;
}

export interface ChatResponse {
  response: string;
  medicines: Medicine[];
  extracted_text?: string;
  confidence: number;
  source_attribution: SourceMatch[];
  ai_extracted_medicines: string[];
  conversation_id?: string;
  search_type: string;
}

