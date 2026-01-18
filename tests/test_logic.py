import unittest
import asyncio
import sys
from unittest.mock import MagicMock, AsyncMock

# --- MOCKING DEPENDENCIES START ---
# We mock these because the environment is missing them, but we want to verify the logic flow.
sys.modules["langchain_community"] = MagicMock()
sys.modules["langchain_community.document_loaders"] = MagicMock()
sys.modules["langchain_community.vectorstores"] = MagicMock()
sys.modules["langchain"] = MagicMock()
sys.modules["langchain.text_splitter"] = MagicMock()
sys.modules["langchain.prompts"] = MagicMock()
sys.modules["langchain.schema"] = MagicMock()
sys.modules["langchain_google_vertexai"] = MagicMock()
sys.modules["langchain_chroma"] = MagicMock()

# Mock FastAPI to allow decorators to work
fastapi_mock = MagicMock()
def pass_through_decorator(*args, **kwargs):
    def decorator(func):
        return func
    return decorator
fastapi_mock.APIRouter.return_value.post.side_effect = pass_through_decorator
fastapi_mock.APIRouter.return_value.get.side_effect = pass_through_decorator
fastapi_mock.APIRouter.return_value.delete.side_effect = pass_through_decorator
sys.modules["fastapi"] = fastapi_mock

sys.modules["fastapi.staticfiles"] = MagicMock()
sys.modules["uvicorn"] = MagicMock()

# Since we mocked fastapi, we need to ensure the models imported from it (if any) or used by it behave sanely.
# However, app.models.models uses pydantic.BaseModel which is usually available. 
# If pydantic is missing, we need to mock that too.
try:
    import pydantic
except ImportError:
    sys.modules["pydantic"] = MagicMock()
    # If pydantic is mocked, BaseModel needs to be a class we can inherit from
    sys.modules["pydantic"].BaseModel = object 
# --- MOCKING DEPENDENCIES END ---

from app.models.models import AssessmentRequest, ChatRequest, Patient, AssessmentResponse, ChatResponse, Citation
from app.api.routes import assess_patient, chat

# Mock Data
MOCK_PATIENT = Patient(
    patient_id="PT-101",
    name="Test Patient",
    age=55,
    gender="Male",
    smoking_history="Current Smoker",
    symptoms=["cough"],
    symptom_duration_days=10
)

MOCK_ASSESSMENT_RESPONSE = AssessmentResponse(
    patient_id="PT-101",
    risk_assessment="Urgent Referral",
    reasoning="Test Reasoning",
    citations=[Citation(source="NG12", page=1, excerpt="Test excerpt")]
)

MOCK_CHAT_RESPONSE = ChatResponse(
    session_id="test_session",
    answer="Test Answer",
    citations=[]
)

class TestAppLogic(unittest.TestCase):
    def setUp(self):
        # Mock Services
        self.mock_patient_service = MagicMock()
        self.mock_rag_service = MagicMock()
        self.mock_agent_service = MagicMock()

    def test_assess_patient_logic(self):
        """Test the assessment endpoint logic with mocked services"""
        # Setup Mocks
        self.mock_patient_service.get_patient.return_value = MOCK_PATIENT
        self.mock_agent_service.assess_patient = AsyncMock(return_value=MOCK_ASSESSMENT_RESPONSE)

        # Execute (simulate async call)
        request = AssessmentRequest(patient_id="PT-101")
        response = asyncio.run(assess_patient(
            request=request, 
            patient_service=self.mock_patient_service, 
            agent_service=self.mock_agent_service
        ))

        # Asserts
        self.assertEqual(response.patient_id, "PT-101")
        self.assertEqual(response.risk_assessment, "Urgent Referral")
        self.mock_patient_service.get_patient.assert_called_once_with("PT-101")
        self.mock_agent_service.assess_patient.assert_called_once()
        
    def test_chat_logic(self):
        """Test the chat endpoint logic"""
        # Setup Mocks
        self.mock_agent_service.chat = AsyncMock(return_value=MOCK_CHAT_RESPONSE)

        # Execute
        request = ChatRequest(session_id="test_session", message="hello", top_k=5)
        response = asyncio.run(chat(
            request=request,
            agent_service=self.mock_agent_service
        ))

        # Asserts
        self.assertEqual(response.answer, "Test Answer")
        self.mock_agent_service.chat.assert_called_once()

if __name__ == "__main__":
    unittest.main()
