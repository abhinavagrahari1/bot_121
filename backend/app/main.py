"""
FastAPI application entry point.
"""

import logging
import sys
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from app.config import settings
from app.api import chat, conversation
from app.services.rag_service import RAGService
from app.services.db_service import DatabaseService

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[logging.StreamHandler(sys.stdout)]
)

logger = logging.getLogger(__name__)

app = FastAPI(
    title="Medical Chatbot API",
    description="API with OpenAI, Clinical-BERT, and Hybrid search modes",
    version="2.0.0"
)

# CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.allowed_origins_list,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Include routers
app.include_router(chat.router, prefix="/api", tags=["chat"])
app.include_router(conversation.router, prefix="/api", tags=["conversation"])


@app.on_event("startup")
async def startup_event():
    """Log application startup."""
    logger.info("=" * 80)
    logger.info("🚀 [STARTUP] Medical Chatbot API starting...")
    logger.info(f"   Environment: {settings.ENVIRONMENT}")
    logger.info(f"   Debug Mode: {settings.DEBUG}")
    logger.info(f"   CORS Origins: {settings.ALLOWED_ORIGINS}")
    logger.info(f"   ChromaDB Path: {settings.CHROMA_PERSIST_DIR}")
    logger.info(f"   DynamoDB Table: {settings.DYNAMODB_TABLE_NAME}")
    logger.info(f"   DynamoDB Region: {settings.AWS_REGION}")
    logger.info("=" * 80)


@app.on_event("shutdown")
async def shutdown_event():
    """Log application shutdown."""
    logger.info("=" * 80)
    logger.info("🛑 [SHUTDOWN] Medical Chatbot API shutting down...")
    logger.info("=" * 80)


@app.get("/health")
async def health_check():
    """Health check endpoint."""
    logger.info("🏥 [HEALTH] Health check requested")
    return {
        "status": "healthy",
        "environment": settings.ENVIRONMENT,
        "search_modes": ["openai", "clinical", "hybrid"]
    }


@app.get("/diagnostics")
async def diagnostics():
    """Diagnostic endpoint to check database and collection status."""
    logger.info("=" * 80)
    logger.info("🔍 [DIAGNOSTICS] Running system diagnostics...")
    logger.info("-" * 80)
    
    rag_service = RAGService()
    db_service = DatabaseService()
    
    diagnostics = {
        "chromadb": {},
        "dynamodb": {},
        "status": "ok"
    }
    
    # Check ChromaDB collections
    logger.info("📦 Checking ChromaDB collections...")
    for search_type in ["openai", "clinical", "hybrid"]:
        logger.info(f"   Checking {search_type} collection...")
        collection = rag_service._get_collection(search_type)
        if collection:
            count = collection.count()
            status = "populated" if count > 0 else "empty"
            diagnostics["chromadb"][search_type] = {
                "collection_name": rag_service._get_collection_name(search_type),
                "item_count": count,
                "status": status
            }
            logger.info(f"   ✅ {search_type}: {count} items ({status})")
        else:
            diagnostics["chromadb"][search_type] = {
                "status": "not_available"
            }
            logger.warning(f"   ⚠️  {search_type}: Collection not available")
    
    # Check DynamoDB
    logger.info("💾 Checking DynamoDB connection...")
    try:
        medicines = await db_service.get_all_medicines()
        diagnostics["dynamodb"] = {
            "table_name": settings.DYNAMODB_TABLE_NAME,
            "medicine_count": len(medicines),
            "status": "connected"
        }
        logger.info(f"   ✅ DynamoDB: Connected (table: {settings.DYNAMODB_TABLE_NAME}, medicines: {len(medicines)})")
    except Exception as e:
        diagnostics["dynamodb"] = {
            "status": "error",
            "error": str(e)
        }
        diagnostics["status"] = "warning"
        logger.error(f"   ❌ DynamoDB: Error - {str(e)}")
    
    # Overall status
    empty_collections = [
        name for name, info in diagnostics["chromadb"].items()
        if info.get("item_count", 0) == 0
    ]
    if empty_collections:
        diagnostics["status"] = "warning"
        diagnostics["message"] = f"Empty ChromaDB collections: {', '.join(empty_collections)}. Run setup_embeddings.py to populate."
        logger.warning(f"   ⚠️  Empty collections detected: {', '.join(empty_collections)}")
    
    logger.info("-" * 80)
    logger.info(f"✅ [DIAGNOSTICS] Diagnostics complete (status: {diagnostics['status']})")
    logger.info("=" * 80)
    
    return diagnostics


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)

