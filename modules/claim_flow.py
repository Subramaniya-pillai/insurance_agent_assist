"""
Claim Flow Module
Handles accident claim processing for existing customers
"""

import streamlit as st
import json
import sqlite3
from datetime import datetime, timedelta
from typing import Dict, List, Any, Optional, Tuple
import re
import logging
from dataclasses import dataclass

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

@dataclass
class ClaimData:
    """Data structure for claim information"""
    claim_id: str
    customer_id: str
    incident_date: str
    incident_time: str
    location: str
    description: str
    vehicle_info: Dict[str, str]
    damage_description: str
    other_party_info: Dict[str, str]
    witnesses: List[Dict[str, str]]
    police_report: str
    photos: List[str]
    status: str
    assigned_repair_shop: Optional[str]
    estimated_cost: Optional[float]
    created_date: str

class ClaimFlowManager:
    """Manages the accident claim processing workflow"""
    
    def __init__(self, db_path: str = "claims.db"):
        """
        Initialize the claim flow manager
        
        Args:
            db_path: Path to SQLite database file
        """
        self.db_path = db_path
        self._initialize_database()
        self.repair_partners = self._load_repair_partners()
        self.claim_templates = self._load_claim_templates()
    
    def _initialize_database(self):
        """Initialize the SQLite database for claims"""
        try:
            conn = sqlite3.connect(self.db_path)
            cursor = conn.cursor()
            
            # Create claims table
            cursor.execute('''
                CREATE TABLE IF NOT EXISTS claims (
                    claim_id TEXT PRIMARY KEY,
                    customer_id TEXT NOT NULL,
                    incident_date TEXT NOT NULL,
                    incident_time TEXT NOT NULL,
                    location TEXT NOT NULL,
                    description TEXT NOT NULL,
                    vehicle_info TEXT NOT NULL,
                    damage_description TEXT NOT NULL,
                    other_party_info TEXT NOT NULL,
                    witnesses TEXT NOT NULL,
                    police_report TEXT,
                    photos TEXT,
                    status TEXT NOT NULL,
                    assigned_repair_shop TEXT,
                    estimated_cost REAL,
                    created_date TEXT NOT NULL,
                    updated_date TEXT
                )
            ''')
            
            # Create repair partners table
            cursor.execute('''
                CREATE TABLE IF NOT EXISTS repair_partners (
                    shop_id TEXT PRIMARY KEY,
                    name TEXT NOT NULL,
                    address TEXT NOT NULL,
                    phone TEXT NOT NULL,
                    specialties TEXT NOT NULL,
                    rating REAL,
                    availability TEXT NOT NULL
                )
            ''')
            
            conn.commit()
            conn.close()
            logger.info("Database initialized successfully")
            
        except Exception as e:
            logger.error(f"Error initializing database: {str(e)}")
    
    def _load_repair_partners(self) -> List[Dict[str, Any]]:
        """Load repair partner information"""
        return [
            {
                "shop_id": "RP001",
                "name": "Premier Auto Repair",
                "address": "123 Main St, Anytown, ST 12345",
                "phone": "(555) 123-4567",
                "specialties": ["collision", "body work", "paint"],
                "rating": 4.8,
                "availability": "immediate"
            },
            {
                "shop_id": "RP002",
                "name": "Express Body Shop",
                "address": "456 Oak Ave, Anytown, ST 12345",
                "phone": "(555) 987-6543",
                "specialties": ["collision", "frame work", "detailing"],
                "rating": 4.6,
                "availability": "within_24h"
            },
            {
                "shop_id": "RP003",
                "name": "Quality Auto Care",
                "address": "789 Pine St, Anytown, ST 12345",
                "phone": "(555) 456-7890",
                "specialties": ["mechanical", "electrical", "collision"],
                "rating": 4.9,
                "availability": "within_48h"
            }
        ]
    
    def _load_claim_templates(self) -> Dict[str, Any]:
        """Load claim form templates"""
        return {
            "auto_accident": {
                "required_fields": [
                    "incident_date", "incident_time", "location", "description",
                    "vehicle_info", "damage_description", "other_party_info"
                ],
                "optional_fields": [
                    "witnesses", "police_report", "photos"
                ],
                "vehicle_fields": [
                    "year", "make", "model", "vin", "license_plate", "color"
                ]
            }
        }
    
    def extract_claim_info_from_transcript(self, transcript: str) -> Dict[str, Any]:
        """
        Extract claim information from conversation transcript
        
        Args:
            transcript: Full conversation transcript
            
        Returns:
            Dictionary containing extracted claim information
        """
        try:
            extracted_info = {
                "incident_date": None,
                "incident_time": None,
                "location": None,
                "description": None,
                "vehicle_info": {},
                "damage_description": None,
                "other_party_info": {},
                "witnesses": [],
                "police_report": None,
                "confidence_scores": {}
            }
            
            transcript_lower = transcript.lower()
            
            # Extract date information
            date_patterns = [
                r'(yesterday|today|monday|tuesday|wednesday|thursday|friday|saturday|sunday)',
                r'(\d{1,2}/\d{1,2}/\d{2,4})',
                r'(\d{1,2}-\d{1,2}-\d{2,4})',
                r'(january|february|march|april|may|june|july|august|september|october|november|december)\s+\d{1,2}'
            ]
            
            for pattern in date_patterns:
                match = re.search(pattern, transcript_lower)
                if match:
                    extracted_info["incident_date"] = match.group(1)
                    extracted_info["confidence_scores"]["incident_date"] = 0.7
                    break
            
            # Extract time information
            time_patterns = [
                r'(\d{1,2}:\d{2}\s*(?:am|pm))',
                r'(\d{1,2}\s*(?:am|pm))',
                r'(morning|afternoon|evening|night)'
            ]
            
            for pattern in time_patterns:
                match = re.search(pattern, transcript_lower)
                if match:
                    extracted_info["incident_time"] = match.group(1)
                    extracted_info["confidence_scores"]["incident_time"] = 0.6
                    break
            
            # Extract location
            location_keywords = ['at', 'on', 'near', 'by', 'corner of', 'intersection']
            for keyword in location_keywords:
                pattern = f'{keyword}\\s+([^.!?]{{10,50}})'
                match = re.search(pattern, transcript_lower)
                if match:
                    extracted_info["location"] = match.group(1).strip()
                    extracted_info["confidence_scores"]["location"] = 0.5
                    break
            
            # Extract vehicle information
            vehicle_patterns = {
                "year": r'(20\d{2}|\d{4})\s+(?:year)',
                "make": r'(toyota|honda|ford|chevrolet|bmw|mercedes|audi|lexus|nissan|hyundai)',
                "model": r'(camry|civic|focus|malibu|accord|corolla|altima|sonata)',
                "color": r'(red|blue|green|black|white|silver|gray|grey|yellow|brown)'
            }
            
            for field, pattern in vehicle_patterns.items():
                match = re.search(pattern, transcript_lower)
                if match:
                    extracted_info["vehicle_info"][field] = match.group(1)
                    extracted_info["confidence_scores"][f"vehicle_{field}"] = 0.6
            
            # Extract damage description
            damage_keywords = ['damage', 'hit', 'collision', 'crash', 'accident', 'bent', 'broken', 'dented']
            for keyword in damage_keywords:
                pattern = f'{keyword}[^.!?]*'
                matches = re.findall(pattern, transcript_lower)
                if matches:
                    extracted_info["damage_description"] = matches[0]
                    extracted_info["confidence_scores"]["damage_description"] = 0.8
                    break
            
            # Extract other party information
            other_party_patterns = [
                r'(other driver|other party|other car|other vehicle)',
                r'(he|she|they)\s+(?:was|were|had|drove)'
            ]
            
            for pattern in other_party_patterns:
                match = re.search(pattern, transcript_lower)
                if match:
                    extracted_info["other_party_info"]["involvement"] = "yes"
                    extracted_info["confidence_scores"]["other_party"] = 0.5
                    break
            
            # Extract police report information
            police_patterns = [
                r'(police report|police report number|report number)',
                r'(officer|police|cop)\\s+([^.!?]*)'
            ]
            
            for pattern in police_patterns:
                match = re.search(pattern, transcript_lower)
                if match:
                    extracted_info["police_report"] = match.group(0)
                    extracted_info["confidence_scores"]["police_report"] = 0.7
                    break
            
            return extracted_info
            
        except Exception as e:
            logger.error(f"Error extracting claim info: {str(e)}")
            return {"error": str(e)}
    
    def create_claim(self, claim_data: ClaimData) -> Dict[str, Any]:
        """
        Create a new claim in the database
        
        Args:
            claim_data: ClaimData object containing claim information
            
        Returns:
            Dictionary containing creation result
        """
        try:
            conn = sqlite3.connect(self.db_path)
            cursor = conn.cursor()
            
            # Insert claim into database
            cursor.execute('''
                INSERT INTO claims (
                    claim_id, customer_id, incident_date, incident_time, location,
                    description, vehicle_info, damage_description, other_party_info,
                    witnesses, police_report, photos, status, assigned_repair_shop,
                    estimated_cost, created_date
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ''', (
                claim_data.claim_id,
                claim_data.customer_id,
                claim_data.incident_date,
                claim_data.incident_time,
                claim_data.location,
                claim_data.description,
                json.dumps(claim_data.vehicle_info),
                claim_data.damage_description,
                json.dumps(claim_data.other_party_info),
                json.dumps(claim_data.witnesses),
                claim_data.police_report,
                json.dumps(claim_data.photos),
                claim_data.status,
                claim_data.assigned_repair_shop,
                claim_data.estimated_cost,
                claim_data.created_date
            ))
            
            conn.commit()
            conn.close()
            
            logger.info(f"Claim {claim_data.claim_id} created successfully")
            return {
                "success": True,
                "claim_id": claim_data.claim_id,
                "message": "Claim created successfully"
            }
            
        except Exception as e:
            logger.error(f"Error creating claim: {str(e)}")
            return {
                "success": False,
                "error": str(e)
            }
    
    def assign_repair_shop(self, claim_id: str, damage_type: str) -> Dict[str, Any]:
        """
        Assign a repair shop based on damage type and availability
        
        Args:
            claim_id: Claim ID
            damage_type: Type of damage (collision, mechanical, etc.)
            
        Returns:
            Dictionary containing assignment result
        """
        try:
            # Find best repair shop based on damage type
            suitable_shops = [
                shop for shop in self.repair_partners
                if damage_type in shop["specialties"]
            ]
            
            if not suitable_shops:
                suitable_shops = self.repair_partners  # Fallback to all shops
            
            # Sort by rating and availability
            suitable_shops.sort(key=lambda x: (x["rating"], x["availability"] == "immediate"), reverse=True)
            
            assigned_shop = suitable_shops[0]
            
            # Update claim in database
            conn = sqlite3.connect(self.db_path)
            cursor = conn.cursor()
            
            cursor.execute('''
                UPDATE claims 
                SET assigned_repair_shop = ?, updated_date = ?
                WHERE claim_id = ?
            ''', (assigned_shop["shop_id"], datetime.now().isoformat(), claim_id))
            
            conn.commit()
            conn.close()
            
            return {
                "success": True,
                "assigned_shop": assigned_shop,
                "message": f"Assigned to {assigned_shop['name']}"
            }
            
        except Exception as e:
            logger.error(f"Error assigning repair shop: {str(e)}")
            return {
                "success": False,
                "error": str(e)
            }
    
    def get_claim_status(self, claim_id: str) -> Dict[str, Any]:
        """
        Get current status of a claim
        
        Args:
            claim_id: Claim ID
            
        Returns:
            Dictionary containing claim status information
        """
        try:
            conn = sqlite3.connect(self.db_path)
            cursor = conn.cursor()
            
            cursor.execute('SELECT * FROM claims WHERE claim_id = ?', (claim_id,))
            row = cursor.fetchone()
            
            if row:
                claim_info = {
                    "claim_id": row[0],
                    "customer_id": row[1],
                    "incident_date": row[2],
                    "incident_time": row[3],
                    "location": row[4],
                    "description": row[5],
                    "vehicle_info": json.loads(row[6]),
                    "damage_description": row[7],
                    "other_party_info": json.loads(row[8]),
                    "witnesses": json.loads(row[9]),
                    "police_report": row[10],
                    "photos": json.loads(row[11]),
                    "status": row[12],
                    "assigned_repair_shop": row[13],
                    "estimated_cost": row[14],
                    "created_date": row[15],
                    "updated_date": row[16]
                }
                
                # Get repair shop info if assigned
                if claim_info["assigned_repair_shop"]:
                    repair_shop = next(
                        (shop for shop in self.repair_partners 
                         if shop["shop_id"] == claim_info["assigned_repair_shop"]), 
                        None
                    )
                    claim_info["repair_shop_info"] = repair_shop
                
                return claim_info
            else:
                return {"error": "Claim not found"}
                
        except Exception as e:
            logger.error(f"Error getting claim status: {str(e)}")
            return {"error": str(e)}
    
    def generate_next_steps(self, claim_id: str) -> List[str]:
        """
        Generate next steps for claim processing
        
        Args:
            claim_id: Claim ID
            
        Returns:
            List of next steps
        """
        try:
            claim_info = self.get_claim_status(claim_id)
            if "error" in claim_info:
                return ["Error retrieving claim information"]
            
            steps = []
            status = claim_info["status"]
            
            if status == "created":
                steps.extend([
                    "Review claim details for completeness",
                    "Contact customer to verify information",
                    "Schedule vehicle inspection",
                    "Assign claim to adjuster"
                ])
            elif status == "assigned":
                steps.extend([
                    "Contact repair shop to confirm assignment",
                    "Schedule vehicle drop-off",
                    "Provide customer with repair timeline",
                    "Set up rental car if applicable"
                ])
            elif status == "in_progress":
                steps.extend([
                    "Monitor repair progress",
                    "Update customer on timeline",
                    "Review repair estimates",
                    "Process payment authorization"
                ])
            elif status == "completed":
                steps.extend([
                    "Verify repairs are satisfactory",
                    "Process final payment",
                    "Close claim file",
                    "Send customer satisfaction survey"
                ])
            
            return steps
            
        except Exception as e:
            logger.error(f"Error generating next steps: {str(e)}")
            return ["Error generating next steps"]

# Global claim flow manager instance
@st.cache_resource
def get_claim_flow_manager(db_path: str = "claims.db") -> ClaimFlowManager:
    """Get a cached claim flow manager instance"""
    return ClaimFlowManager(db_path)

def demo_claim_flow():
    """Demo function for testing claim flow"""
    claim_manager = get_claim_flow_manager()
    
    # Sample transcript
    transcript = """
    Customer: Hi, I need to file a claim for an accident that happened yesterday around 3 PM. 
    I was rear-ended at the intersection of Main Street and Oak Avenue. The other driver 
    was at fault and admitted it. My 2020 Honda Civic was damaged in the rear. 
    I have the police report number 789. Can you help me get this started?
    """
    
    # Extract claim information
    extracted_info = claim_manager.extract_claim_info_from_transcript(transcript)
    print("Extracted Claim Information:")
    for key, value in extracted_info.items():
        if key != "confidence_scores":
            print(f"{key}: {value}")
    
    # Create sample claim
    claim_data = ClaimData(
        claim_id="CLM001",
        customer_id="CUST123",
        incident_date="yesterday",
        incident_time="3 PM",
        location="Main Street and Oak Avenue",
        description="Rear-end collision",
        vehicle_info={"year": "2020", "make": "Honda", "model": "Civic"},
        damage_description="Rear damage",
        other_party_info={"at_fault": "yes"},
        witnesses=[],
        police_report="789",
        photos=[],
        status="created",
        assigned_repair_shop=None,
        estimated_cost=None,
        created_date=datetime.now().isoformat()
    )
    
    # Create claim
    result = claim_manager.create_claim(claim_data)
    print(f"\nClaim Creation: {result}")
    
    # Assign repair shop
    assignment = claim_manager.assign_repair_shop("CLM001", "collision")
    print(f"Repair Shop Assignment: {assignment}")

if __name__ == "__main__":
    demo_claim_flow()

