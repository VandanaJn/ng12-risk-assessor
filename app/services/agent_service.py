import json
from typing import List
from langchain_google_vertexai import ChatVertexAI
from langchain_core.prompts import PromptTemplate
from langchain_core.messages import HumanMessage, SystemMessage

from app.models.models import Patient, AssessmentResponse, ChatResponse, Citation
from app.services.rag_service import RagService

class AgentService:
    def __init__(self, rag_service: RagService):
        self.rag_service = rag_service
        # Initialize Gemini 2.0 Flash (Experimental)
        self.llm = ChatVertexAI(
            model_name="gemini-2.0-flash-exp",
            temperature=0.1,
            project="ng12-cancer-risk-assessor",
            location="us-central1"
        ) 
        # Using a preview model or stable if available, e.g., gemini-1.5-pro

    async def assess_patient(self, patient: Patient) -> AssessmentResponse:
        # 1. Formulate Query from Symptoms
        query = f"cancer referral criteria for {patient.gender} age {patient.age} with {', '.join(patient.symptoms)}"
        
        # 2. Retrieve Guidelines
        citations = self.rag_service.search(query, k=5)
        context_text = "\n\n".join([f"[Source: Page {c.page}] {c.excerpt}" for c in citations])

        # 3. Construct Prompt
        system_prompt = """You are an expert Clinical Decision Support Agent specialized in the NG12 Cancer Guidelines.
Your task is to assess a patient's risk based *strictly* on the provided NG12 guideline excerpts and the patient's data.

Determine if the patient meets criteria for:
- Urgent Referral (for suspected cancer)
- Urgent Investigation (e.g., Chest X-ray, Ultrasound)
- Routine Referral
- Safety Netting / Watch & Wait

Output valid JSON strictly adhering to this schema:
{
  "risk_assessment": "...",
  "reasoning": "...",
  "citations": [ { "source": "...", "page": 0, "excerpt": "..." } ]
}
Do not include markdown formatting like ```json ... ``` in the response, just the raw JSON string.
"""
        
        user_message = f"""
Patient Data:
- ID: {patient.patient_id}
- Age: {patient.age}
- Gender: {patient.gender}
- Smoking History: {patient.smoking_history}
- Symptoms: {patient.symptoms}
- Symptom Duration: {patient.symptom_duration_days} days

Relevant NG12 Guidelines:
{context_text}

Provide your assessment.
"""
        
        # 4. Call Model
        response = self.llm.invoke([
            SystemMessage(content=system_prompt),
            HumanMessage(content=user_message)
        ])
        
        # 5. Parse Output
        content = response.content.strip()
        # Clean up markdown if present, despite instructions
        if content.startswith("```json"):
            content = content[7:]
        if content.endswith("```"):
            content = content[:-3]
        
        try:
            result_json = json.loads(content.strip())
            # Map back to our models
            output_citations = [
                Citation(source=c.get("source", "NG12"), page=c.get("page", 0), excerpt=c.get("excerpt", ""))
                for c in result_json.get("citations", [])
            ]
            
            return AssessmentResponse(
                patient_id=patient.patient_id,
                risk_assessment=result_json.get("risk_assessment", "Unknown"),
                reasoning=result_json.get("reasoning", ""),
                citations=output_citations
            )
        except json.JSONDecodeError:
             return AssessmentResponse(
                patient_id=patient.patient_id,
                risk_assessment="Error",
                reasoning="Failed to parse agent response.",
                citations=[]
            )

    async def chat(self, message: str, session_id: str, history: List[str] = []) -> ChatResponse:
        # 1. Refine Query (if history exists)
        search_query = message
        if history:
            # Increased context window for Flash model
            history_text = "\n".join(history[-20:])
            rewrite_prompt = f"""Given the following conversation history and a follow-up question, rephrase the follow-up question to be a standalone question.
Chat History:
{history_text}
Follow Up Input: {message}
Standalone Question:"""
            
            # We use the same LLM for rewriting. 
            # In a production app, you might use a faster/cheaper model (like Flash) for this specific step.
            rewrite_response = await self.llm.ainvoke([HumanMessage(content=rewrite_prompt)])
            search_query = rewrite_response.content.strip()
            print(f"Original Query: {message} -> Rewritten Query: {search_query}")

        # 2. Retrieve using the (potentially rewritten) query
        citations = self.rag_service.search(search_query, k=5)
        context_text = "\n\n".join([f"[Source: Page {c.page}] {c.excerpt}" for c in citations])
        
        # 3. Prompt for Answer
        system_prompt = """You are a helpful assistant answering clinical questions based on the NG12 Cancer Guidelines. 
Use the provided Context to answer the user's question. 
If the answer is not in the context, say so. 
Always cite your sources using the page numbers provided in the Context.
"""
        
        # We pass the ORIGINAL history and request to the answering model to maintain the conversational flow,
        # but we injected the RELEVANT context based on the rewritten query.
        history_text_for_prompt = "\n".join(history[-20:])
        
        user_message = f"""
Context:
{context_text}

Conversation History:
{history_text_for_prompt}

User Question: {message}

Answer:
"""
        # 4. Call Model using ainvoke for async
        response = await self.llm.ainvoke([
            SystemMessage(content=system_prompt),
            HumanMessage(content=user_message)
        ])
        
        return ChatResponse(
            session_id=session_id,
            answer=response.content,
            citations=citations
        )
