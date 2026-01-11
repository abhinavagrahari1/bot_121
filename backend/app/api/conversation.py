"""
Conversation/Session management API endpoints.
"""

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel
from typing import Optional, List, Dict
import logging
from app.services.conversation_service import conversation_service

logger = logging.getLogger(__name__)
router = APIRouter()


class ConversationInfo(BaseModel):
    conversation_id: str
    message_count: int
    messages: List[Dict]
    recent_user_messages: List[str]


@router.get("/conversation/{conversation_id}")
async def get_conversation(conversation_id: str):
    """
    Get conversation history for a specific session.
    """
    logger.info(f"📚 [CONV_API] Getting conversation: {conversation_id[:8]}...")
    try:
        history = conversation_service.get_history(conversation_id)
        recent_user = conversation_service.get_recent_user_messages(conversation_id, count=10)
        
        logger.info(f"   ✅ Found {len(history)} messages")
        
        return ConversationInfo(
            conversation_id=conversation_id,
            message_count=len(history),
            messages=history,
            recent_user_messages=recent_user
        )
    except Exception as e:
        logger.error(f"   ❌ Error getting conversation: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/conversations")
async def list_conversations():
    """
    List all active conversations (for debugging).
    """
    logger.info("📋 [CONV_API] Listing all conversations...")
    try:
        count = conversation_service.get_conversation_count()
        logger.info(f"   ✅ Found {count} active conversations")
        
        return {
            "total_conversations": count,
            "note": "Use /conversation/{id} to get details of a specific conversation"
        }
    except Exception as e:
        logger.error(f"   ❌ Error listing conversations: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))


@router.delete("/conversation/{conversation_id}")
async def delete_conversation(conversation_id: str):
    """
    Delete a conversation session.
    """
    logger.info(f"🗑️  [CONV_API] Deleting conversation: {conversation_id[:8]}...")
    try:
        conversation_service.clear_conversation(conversation_id)
        logger.info(f"   ✅ Conversation deleted")
        return {"message": f"Conversation {conversation_id} deleted successfully"}
    except Exception as e:
        logger.error(f"   ❌ Error deleting conversation: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))

