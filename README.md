# Medical Chatbot - AI-Powered Medicine Search & Consultation

An intelligent medical chatbot application that provides medicine information using multiple search strategies, AI-powered intent detection, and multi-modal input support (text, images, PDFs).

## Features

### Core Capabilities
- **Multi-Modal Input**: Process text queries, images (prescriptions, medicine labels), and PDF documents
- **Intent Detection**: Automatically detects user intent (search, follow-up, comparison, correction)
- **Medicine Extraction**: AI-powered extraction of medicine names from text and images
- **Patient Context**: Extracts and maintains patient context (age group, conditions, allergies)
- **Source Attribution**: Grounding system that shows how results match the database
- **Confidence Scoring**: Calculates confidence scores for search results
- **Conversation Management**: Maintains conversation history and context across sessions

### Search Modes
- **OpenAI**: Uses OpenAI embeddings (text-embedding-3-small) for semantic search
- **Clinical-BERT**: Uses Bio_ClinicalBERT model for clinical domain-specific embeddings
- **Hybrid**: Combines semantic and keyword search for comprehensive results

### Advanced Features
- **RAG (Retrieval Augmented Generation)**: Intelligent retrieval of relevant medicine information
- **Smart RAG Decision**: Automatically determines when to use RAG based on intent and context
- **OCR Support**: Extracts text from images and PDFs using OCR and vision models
- **Context Filtering**: Filters results based on patient context (age, conditions, allergies)
- **Real-time Switching**: Change search type on the fly without breaking conversation flow

## Architecture

### Backend (FastAPI)

```
backend/
├── app/
│   ├── api/
│   │   ├── chat.py              # Main chat endpoint with multi-modal support
│   │   ├── conversation.py      # Conversation/session management
│   │   └── schemas.py           # Request/response models
│   ├── services/
│   │   ├── ai_service.py        # AI processing (intent, extraction, vision)
│   │   ├── rag_service.py       # Unified RAG service for all search types
│   │   ├── openai_embedding_service.py    # OpenAI embeddings
│   │   ├── clinical_embedding_service.py  # Clinical-BERT embeddings
│   │   ├── db_service.py        # DynamoDB operations
│   │   ├── conversation_service.py         # Conversation history management
│   │   ├── attribution_service.py         # Source attribution/grounding
│   │   ├── confidence_service.py           # Confidence calculation
│   │   ├── context_service.py             # Patient context extraction
│   │   ├── context_filter_service.py      # Context-based filtering
│   │   ├── matching_service.py             # Medicine matching logic
│   │   ├── ocr_service.py                  # OCR for image/PDF processing
│   │   └── response_service.py             # Response generation
│   ├── models/
│   │   └── medicine.py          # Medicine data model
│   ├── config.py                # Configuration settings
│   └── main.py                  # FastAPI application entry point
├── chroma_db/                   # ChromaDB vector database storage
├── requirements.txt             # Python dependencies
└── setup_embeddings.py          # Script to populate embeddings
```

### Frontend (Next.js + TypeScript)

```
frontend/
├── app/
│   ├── page.tsx                 # Main page
│   ├── layout.tsx               # Root layout
│   └── globals.css              # Global styles
├── components/
│   ├── ChatInterface.tsx        # Main chat component
│   └── SourceAttribution/
│       └── SourceAttributionSidebar.tsx  # Source attribution UI
├── lib/
│   └── api.ts                   # API client
└── types/
    └── index.ts                 # TypeScript type definitions
```

## Setup

### Prerequisites
- Python 3.8+
- Node.js 18+
- AWS account with DynamoDB access (or local DynamoDB)
- OpenAI API key

### Backend Setup

1. **Install dependencies:**
```bash
cd backend
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
pip install -r requirements.txt
```

2. **Set up environment variables** (create `.env` file in `backend/`):
```env
OPENAI_API_KEY=your_openai_api_key_here
AWS_REGION=ap-south-1
AWS_ACCESS_KEY_ID=your_aws_access_key
AWS_SECRET_ACCESS_KEY=your_aws_secret_key
DYNAMODB_TABLE_NAME=hospital-test
DYNAMODB_ENDPOINT_URL=  # Leave empty for AWS, or use local endpoint
CHROMA_PERSIST_DIR=./chroma_db
ENVIRONMENT=development
DEBUG=True
ALLOWED_ORIGINS=http://localhost:3000
```

3. **Set up embeddings** (first time only):
```bash
python setup_embeddings.py
```
This will:
- Download medicine data from DynamoDB
- Generate embeddings for all three search types
- Store them in ChromaDB collections

4. **Run the server:**
```bash
uvicorn app.main:app --reload --port 8000
```

The API will be available at `http://localhost:8000`

**API Endpoints:**
- `POST /api/chat` - Main chat endpoint
- `GET /api/conversation/{conversation_id}` - Get conversation history
- `GET /api/conversations` - List all conversations
- `DELETE /api/conversation/{conversation_id}` - Delete conversation
- `GET /health` - Health check
- `GET /diagnostics` - System diagnostics

### Frontend Setup

1. **Install dependencies:**
```bash
cd frontend
npm install
```

2. **Set environment variable** (create `.env.local` in `frontend/`):
```env
NEXT_PUBLIC_API_URL=http://localhost:8000
```

3. **Run the development server:**
```bash
npm run dev
```

The frontend will be available at `http://localhost:3000`

## Usage

1. Start the backend server (port 8000)
2. Start the frontend server (port 3000)
3. Open browser to `http://localhost:3000`
4. Select search type from dropdown (OpenAI, Clinical-BERT, or Hybrid)
5. Type your query or upload an image/PDF
6. View results with source attribution and confidence scores

### Example Queries
- "What medicine should I take for fever?"
- "Compare Paracetamol and Ibuprofen"
- "I have a headache, what should I take?"
- Upload a prescription image to extract medicines
- "I'm 65 years old with diabetes, is Metformin safe for me?"

## Technical Details

### Search Modes

**OpenAI Mode:**
- Uses `text-embedding-3-small` model
- Fast and efficient for general queries
- Good semantic understanding

**Clinical-BERT Mode:**
- Uses Bio_ClinicalBERT model (~440MB, downloaded on first use)
- Domain-specific embeddings for medical terminology
- Better for clinical queries

**Hybrid Mode:**
- Combines semantic search with keyword matching
- Most comprehensive results
- Best for complex queries

### AI Processing Pipeline

1. **Input Processing**: Text or image/PDF extraction
2. **Intent Detection**: Classifies user intent (search, follow-up, comparison, correction)
3. **Medicine Extraction**: Extracts medicine names from input
4. **Context Extraction**: Extracts patient context (age, conditions, allergies)
5. **RAG Decision**: Determines if RAG search is needed
6. **Vector Search**: Performs semantic/keyword search in ChromaDB
7. **Source Attribution**: Matches results with DynamoDB records
8. **Context Filtering**: Filters results based on patient context
9. **Response Generation**: Generates conversational response
10. **Confidence Calculation**: Computes confidence score

### Data Flow

```
User Input → AI Service (Intent/Extraction) → RAG Service → ChromaDB
                                                              ↓
Response ← Response Service ← Attribution Service ← DynamoDB
```

### Conversation Management

- Conversations are stored in-memory (can be extended to persistent storage)
- Each conversation has a unique ID
- Conversation history is maintained for context
- Supports up to 20 messages in history for context

## Development

### Running Diagnostics

Check system status:
```bash
curl http://localhost:8000/diagnostics
```

### Testing

Backend tests:
```bash
cd backend
pytest
```

### Debugging

- Backend logs are comprehensive with emoji indicators for easy scanning
- Check console for frontend errors
- Use `/diagnostics` endpoint to check database and collection status

## Production Considerations

- [ ] Add persistent conversation storage (Redis/DynamoDB)
- [ ] Implement rate limiting
- [ ] Add authentication/authorization
- [ ] Set up proper error monitoring
- [ ] Configure production CORS origins
- [ ] Use environment-specific configuration
- [ ] Add request validation and sanitization
- [ ] Implement caching for frequent queries
- [ ] Set up CI/CD pipeline
- [ ] Add comprehensive logging and monitoring

## Notes

- Clinical-BERT model (~440MB) will be downloaded automatically on first use
- Each search type uses separate ChromaDB collections
- DynamoDB must contain medicine data in the specified table
- ChromaDB data persists in `backend/chroma_db/` directory
- Image/PDF processing uses OpenAI Vision API and OCR
- Maximum file size: 20MB (configurable in `config.py`)

## License

[Add your license here]

## Contributing

[Add contribution guidelines here]
