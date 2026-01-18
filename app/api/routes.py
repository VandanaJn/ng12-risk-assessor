from fastapi import APIRouter, HTTPException, Depends
from typing import List, Dict

from app.models.models import AssessmentRequest, AssessmentResponse, ChatRequest, ChatResponse
from app.services.patient_service import PatientService
from app.services.rag_service import RagService
from app.services.agent_service import AgentService

router = APIRouter()

# Dependency Injection using simple singletons for this scope
def get_patient_service():
    return PatientService()

def get_rag_service():
    return RagService()

def get_agent_service():
    return AgentService(rag_service=get_rag_service())

# --- In-Memory Chat History ---
# In a real app, use Redis or DB.
chat_history_db: Dict[str, List[str]] = {}

@router.post("/assess", response_model=AssessmentResponse)
async def assess_patient(
    request: AssessmentRequest,
    patient_service: PatientService = Depends(get_patient_service),
    agent_service: AgentService = Depends(get_agent_service)
):
    patient = patient_service.get_patient(request.patient_id)
    if not patient:
        raise HTTPException(status_code=404, detail="Patient not found")
    
    return await agent_service.assess_patient(patient)

@router.post("/chat", response_model=ChatResponse)
async def chat(
    request: ChatRequest,
    agent_service: AgentService = Depends(get_agent_service)
):
    history = chat_history_db.get(request.session_id, [])
    
    # Store user query
    history.append(f"User: {request.message}")
    
    response = await agent_service.chat(request.message, request.session_id, history)
    
    # Store AI response
    history.append(f"AI: {response.answer}")
    chat_history_db[request.session_id] = history
    
    return response

@router.get("/chat/{session_id}/history")
async def get_history(session_id: str):
    return {"history": chat_history_db.get(session_id, [])}

@router.delete("/chat/{session_id}")
async def clear_history(session_id: str):
    if session_id in chat_history_db:
        del chat_history_db[session_id]
    return {"status": "cleared"}
