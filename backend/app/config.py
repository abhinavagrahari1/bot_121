"""
Configuration settings for the application.
"""

from pydantic_settings import BaseSettings
from typing import List


class Settings(BaseSettings):
    # DynamoDB
    AWS_REGION: str = "ap-south-1"
    AWS_ACCESS_KEY_ID: str = ""
    AWS_SECRET_ACCESS_KEY: str = ""
    DYNAMODB_TABLE_NAME: str = "hospital-test"
    DYNAMODB_ENDPOINT_URL: str = ""
    
    # Chroma (Vector DB for RAG)
    CHROMA_PERSIST_DIR: str = "./chroma_db"
    CHROMA_COLLECTION_NAME_OPENAI: str = "medicines-openai"
    CHROMA_COLLECTION_NAME_CLINICAL: str = "medicines-clinical"
    CHROMA_COLLECTION_NAME_HYBRID: str = "medicines-hybrid"
    
    # OpenAI
    OPENAI_API_KEY: str = ""
    
    # Application
    ENVIRONMENT: str = "development"
    DEBUG: bool = True
    SECRET_KEY: str = "your-secret-key-change-in-production"
    
    # CORS
    ALLOWED_ORIGINS: str = "http://localhost:3000"
    
    @property
    def allowed_origins_list(self) -> List[str]:
        return [origin.strip() for origin in self.ALLOWED_ORIGINS.split(",") if origin.strip()]
    
    # File Upload
    MAX_FILE_SIZE: int = 20971520
    UPLOAD_DIR: str = "./uploads"
    
    class Config:
        env_file = ".env"
        case_sensitive = True


settings = Settings()

