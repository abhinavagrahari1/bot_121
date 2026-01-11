"""
Medicine model for DynamoDB.
"""

from typing import Optional
from pydantic import BaseModel


class Medicine(BaseModel):
    """Medicine model for DynamoDB."""
    id: str
    name: str
    generic_name: Optional[str] = None
    brand_name: Optional[str] = None
    dosage: Optional[str] = None
    form: Optional[str] = None
    manufacturer: Optional[str] = None
    indications: Optional[str] = None
    contraindications: Optional[str] = None
    side_effects: Optional[str] = None
    interactions: Optional[str] = None
    storage_conditions: Optional[str] = None
    created_at: Optional[str] = None
    updated_at: Optional[str] = None
    
    @classmethod
    def from_dynamodb_item(cls, item: dict):
        """Convert DynamoDB item to Medicine model."""
        return cls(**item)
    
    def to_dynamodb_item(self) -> dict:
        """Convert Medicine model to DynamoDB item format."""
        item = {}
        for key, value in self.model_dump().items():
            if value is not None:
                item[key] = value
        return item

