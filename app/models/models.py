from typing import List, Optional, Any
from pydantic import BaseModel

# --- Patient Models ---
class Patient(BaseModel):
    patient_id: str
    name: str
    age: int
    gender: str
    smoking_history: str
    symptoms: List[str]
    symptom_duration_days: int

# --- RAG Models ---
class Citation(BaseModel):
    source: str
    page: int
    chunk_id: Optional[str] = None
    excerpt: str

# --- Assessment Models ---
class AssessmentRequest(BaseModel):
    patient_id: str

class AssessmentResponse(BaseModel):
    patient_id: str
    risk_assessment: str  # "Urgent Referral", "Urgent Investigation", "Routine", "Safety Netting"
    reasoning: str
    citations: List[Citation]

# --- Chat Models ---
class ChatRequest(BaseModel):
    session_id: str
    message: str
    top_k: int = 5

class ChatResponse(BaseModel):
    session_id: str
    answer: str
    citations: List[Citation]
