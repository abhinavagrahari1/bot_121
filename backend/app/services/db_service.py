"""
DynamoDB service for querying medicines.
"""

import boto3
from botocore.exceptions import ClientError
from app.config import settings
from app.models.medicine import Medicine
from typing import List, Optional
import logging
import time

logger = logging.getLogger(__name__)


class DatabaseService:
    """Database service using DynamoDB for medicine storage and retrieval."""
    
    def __init__(self):
        logger.info("🔧 [DB_INIT] Initializing DynamoDB service...")
        logger.info(f"   Region: {settings.AWS_REGION}")
        logger.info(f"   Table: {settings.DYNAMODB_TABLE_NAME}")
        
        dynamodb_kwargs = {"region_name": settings.AWS_REGION}
        
        if settings.AWS_ACCESS_KEY_ID and settings.AWS_SECRET_ACCESS_KEY:
            dynamodb_kwargs["aws_access_key_id"] = settings.AWS_ACCESS_KEY_ID
            dynamodb_kwargs["aws_secret_access_key"] = settings.AWS_SECRET_ACCESS_KEY
            logger.debug("   ✅ Using AWS credentials from config")
        else:
            logger.debug("   ℹ️  Using default AWS credentials (IAM role/environment)")
        
        if settings.DYNAMODB_ENDPOINT_URL:
            dynamodb_kwargs["endpoint_url"] = settings.DYNAMODB_ENDPOINT_URL
            logger.info(f"   Endpoint URL: {settings.DYNAMODB_ENDPOINT_URL} (local DynamoDB)")
        
        try:
            self.dynamodb = boto3.resource("dynamodb", **dynamodb_kwargs)
            self.table = self.dynamodb.Table(settings.DYNAMODB_TABLE_NAME)
            logger.info("   ✅ DynamoDB service initialized successfully")
        except Exception as e:
            logger.error(f"   ❌ Failed to initialize DynamoDB: {str(e)}")
            raise
    
    async def get_medicine_by_id(self, medicine_id: str) -> Optional[Medicine]:
        """Get a medicine by ID."""
        logger.debug(f"🔍 [DB_GET] Fetching medicine by ID: {medicine_id}")
        start_time = time.time()
        
        try:
            response = self.table.get_item(Key={"id": medicine_id})
            duration = time.time() - start_time
            
            if "Item" in response:
                medicine = Medicine.from_dynamodb_item(response["Item"])
                logger.debug(f"   ✅ Found medicine: {medicine.name} (took {duration:.3f}s)")
                return medicine
            else:
                logger.debug(f"   ⚠️  Medicine not found: {medicine_id} (took {duration:.3f}s)")
                return None
        except ClientError as e:
            duration = time.time() - start_time
            error_code = e.response.get('Error', {}).get('Code', 'Unknown')
            logger.error(f"   ❌ DynamoDB error getting medicine: {error_code}")
            logger.error(f"   Error: {str(e)}")
            logger.error(f"   Duration: {duration:.3f}s")
            return None
        except Exception as e:
            duration = time.time() - start_time
            logger.error(f"   ❌ Unexpected error getting medicine: {str(e)}")
            logger.error(f"   Duration: {duration:.3f}s")
            return None
    
    async def get_all_medicines(self) -> List[Medicine]:
        """Get all medicines from the table."""
        logger.info("📋 [DB_SCAN] Fetching all medicines from DynamoDB...")
        start_time = time.time()
        
        try:
            response = self.table.scan()
            duration = time.time() - start_time
            
            items = response.get("Items", [])
            medicines = [Medicine.from_dynamodb_item(item) for item in items]
            
            logger.info(f"   ✅ Retrieved {len(medicines)} medicines (took {duration:.3f}s)")
            logger.debug(f"   Scanned items: {len(items)}")
            
            # Log pagination info if present
            if "LastEvaluatedKey" in response:
                logger.warning(f"   ⚠️  Scan incomplete - more items available (pagination required)")
            
            return medicines
        except ClientError as e:
            duration = time.time() - start_time
            error_code = e.response.get('Error', {}).get('Code', 'Unknown')
            logger.error(f"   ❌ DynamoDB error scanning medicines: {error_code}")
            logger.error(f"   Error: {str(e)}")
            logger.error(f"   Duration: {duration:.3f}s")
            return []
        except Exception as e:
            duration = time.time() - start_time
            logger.error(f"   ❌ Unexpected error scanning medicines: {str(e)}")
            logger.error(f"   Duration: {duration:.3f}s")
            return []
    
    async def search_medicine(self, query: str) -> List[Medicine]:
        """Search medicines by name (keyword search)."""
        logger.info(f"🔎 [DB_SEARCH] Performing keyword search for: '{query}'")
        start_time = time.time()
        
        try:
            # First get all medicines
            logger.debug("   Step 1: Fetching all medicines...")
            all_medicines = await self.get_all_medicines()
            logger.debug(f"   Step 1: Retrieved {len(all_medicines)} medicines")
            
            # Then filter by keyword
            query_lower = query.lower()
            logger.debug(f"   Step 2: Filtering by keyword '{query_lower}'...")
            
            results = []
            for medicine in all_medicines:
                matches = False
                match_fields = []
                
                if query_lower in medicine.name.lower():
                    matches = True
                    match_fields.append("name")
                
                if medicine.generic_name and query_lower in medicine.generic_name.lower():
                    matches = True
                    match_fields.append("generic_name")
                
                if medicine.brand_name and query_lower in medicine.brand_name.lower():
                    matches = True
                    match_fields.append("brand_name")
                
                if matches:
                    results.append(medicine)
                    logger.debug(f"      ✓ Match: {medicine.name} (fields: {', '.join(match_fields)})")
            
            duration = time.time() - start_time
            logger.info(f"   ✅ Found {len(results)} matching medicines (took {duration:.3f}s)")
            
            if results:
                logger.debug(f"   Matched medicines: {[m.name for m in results[:5]]}{'...' if len(results) > 5 else ''}")
            
            return results
        except Exception as e:
            duration = time.time() - start_time
            logger.error(f"   ❌ Error searching medicines: {str(e)}")
            logger.error(f"   Duration: {duration:.3f}s")
            return []

