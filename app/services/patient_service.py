import json
from typing import Optional
from app.models.models import Patient

DATA_PATH = "app/data/patients.json"

class PatientService:
    def __init__(self):
        self.patients = self._load_patients()

    def _load_patients(self):
        try:
            with open(DATA_PATH, "r") as f:
                data = json.load(f)
                return {p["patient_id"]: Patient(**p) for p in data}
        except Exception as e:
            print(f"Error loading patients: {e}")
            return {}

    def get_patient(self, patient_id: str) -> Optional[Patient]:
        return self.patients.get(patient_id)
        
    def get_all_patients(self):
        return list(self.patients.values())
