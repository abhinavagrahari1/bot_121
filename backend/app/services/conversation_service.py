"""
Conversation/Session management service.
Stores chat history for context-aware responses.
"""

from typing import List, Dict, Optional
from datetime import datetime
import logging
from collections import defaultdict

logger = logging.getLogger(__name__)


class ConversationService:
    """
    Manages conversation sessions and chat history.
    In production, this should use Redis or a database.
    """
    
    def __init__(self):
        logger.info("🔧 [CONV_INIT] Initializing Conversation Service...")
        # In-memory storage: conversation_id -> list of messages
        # Format: {"role": "user"|"assistant", "content": str, "timestamp": datetime}
        # NOTE: This is stored in memory. In production, use Redis or a database.
        self.conversations: Dict[str, List[Dict]] = defaultdict(list)
        logger.info("   ✅ ConversationService initialized (in-memory storage)")
        logger.info("   📍 Storage location: In-memory dictionary (self.conversations)")
        logger.info("   💡 For production: Use Redis or DynamoDB for persistent storage")
    
    def add_message(
        self,
        conversation_id: str,
        role: str,
        content: str,
        metadata: Optional[Dict] = None
    ):
        """Add a message to the conversation history."""
        logger.debug(f"💬 [CONV_ADD] Adding {role} message to conversation {conversation_id[:8]}...")
        message = {
            "role": role,
            "content": content,
            "timestamp": datetime.now().isoformat(),
        }
        if metadata:
            message["metadata"] = metadata
        
        self.conversations[conversation_id].append(message)
        
        # Keep only last 20 messages (10 user + 10 assistant pairs)
        if len(self.conversations[conversation_id]) > 20:
            removed = len(self.conversations[conversation_id]) - 20
            self.conversations[conversation_id] = self.conversations[conversation_id][-20:]
            logger.debug(f"   ⚠️  Trimmed {removed} old messages (keeping last 20)")
        
        logger.debug(f"   ✅ Message added. Total messages: {len(self.conversations[conversation_id])}")
    
    def get_history(
        self,
        conversation_id: str,
        max_messages: int = 20
    ) -> List[Dict]:
        """Get conversation history."""
        logger.debug(f"📚 [CONV_GET] Getting history for conversation {conversation_id[:8]}...")
        if conversation_id not in self.conversations:
            logger.debug(f"   ⚠️  Conversation not found, returning empty history")
            return []
        
        messages = self.conversations[conversation_id]
        result = messages[-max_messages:] if len(messages) > max_messages else messages
        logger.debug(f"   ✅ Retrieved {len(result)} messages (requested: {max_messages}, total: {len(messages)})")
        return result
    
    def get_recent_user_messages(
        self,
        conversation_id: str,
        count: int = 10
    ) -> List[str]:
        """Get recent user messages for context."""
        logger.debug(f"👤 [CONV_USER] Getting {count} recent user messages...")
        history = self.get_history(conversation_id, max_messages=count * 2)
        user_messages = [msg["content"] for msg in history if msg["role"] == "user"]
        result = user_messages[-count:] if len(user_messages) > count else user_messages
        logger.debug(f"   ✅ Found {len(result)} user messages")
        return result
    
    def get_conversation_context(
        self,
        conversation_id: str,
        max_pairs: int = 10
    ) -> str:
        """
        Get conversation history formatted as context string.
        Returns last N message pairs (user + assistant).
        """
        logger.debug(f"📝 [CONV_CONTEXT] Building context string (max_pairs: {max_pairs})...")
        history = self.get_history(conversation_id, max_messages=max_pairs * 2)
        
        if not history:
            logger.debug("   ⚠️  No history found")
            return ""
        
        context_parts = []
        for msg in history:
            role = msg["role"].capitalize()
            content = msg["content"]
            context_parts.append(f"{role}: {content}")
        
        context = "\n".join(context_parts)
        logger.debug(f"   ✅ Context built ({len(context_parts)} messages)")
        return context
    
    def clear_conversation(self, conversation_id: str):
        """Clear conversation history."""
        logger.info(f"🗑️  [CONV_CLEAR] Clearing conversation {conversation_id[:8]}...")
        if conversation_id in self.conversations:
            message_count = len(self.conversations[conversation_id])
            del self.conversations[conversation_id]
            logger.info(f"   ✅ Cleared {message_count} messages")
        else:
            logger.warning(f"   ⚠️  Conversation not found")
    
    def get_conversation_count(self) -> int:
        """Get total number of active conversations."""
        count = len(self.conversations)
        logger.debug(f"📊 [CONV_COUNT] Active conversations: {count}")
        return count


# Create singleton instance for use across the application
conversation_service = ConversationService()

