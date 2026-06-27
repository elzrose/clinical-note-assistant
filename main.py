import os
import json
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from typing import List, Dict, Any

# Import our compiled LangGraph agent and helper tools
from agent import agent_app, EHR_DB_PATH, load_ehr_db
from langchain_core.messages import HumanMessage

app = FastAPI(title="Clinical Note Assistant API")

# Enable CORS for frontend development
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Define request schemas
class AnalyzeRequest(BaseModel):
    patient_name: str
    transcript: str

class SaveNoteRequest(BaseModel):
    patient_name: str
    soap_note: Dict[str, str]
    icd10_codes: List[Dict[str, str]]

# API Endpoints
@app.post("/api/analyze")
async def analyze_transcript(data: AnalyzeRequest):
    """
    Invokes the LangGraph agent to transcribe, fetch history, generate, and verify the note.
    """
    try:
        # Construct the initial message for the graph
        prompt_content = f"Patient Name: {data.patient_name}\nTranscript: {data.transcript}"
        initial_state = {
            "messages": [HumanMessage(content=prompt_content)],
            "patient_name": data.patient_name,
            "raw_text": data.transcript,
            "structured_note": {},
            "icd10_codes": [],
            "alerts": [],
            "logs": [f"Initializing LangGraph with Patient: '{data.patient_name}'"]
        }
        
        # Run the LangGraph workflow
        final_state = agent_app.invoke(initial_state)
        
        return {
            "success": True,
            "raw_text": final_state.get("raw_text", data.transcript),
            "soap_note": final_state.get("structured_note", {}),
            "icd10_codes": final_state.get("icd10_codes", []),
            "alerts": final_state.get("alerts", []),
            "logs": final_state.get("logs", [])
        }
    except Exception as e:
        import traceback
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=f"Agent analysis failed: {str(e)}")

@app.post("/api/save")
async def save_clinical_note(data: SaveNoteRequest):
    """
    Saves the doctor-approved clinical SOAP note into ehr_db.json database.
    """
    try:
        db = load_ehr_db()
        
        new_note = {
            "patient_name": data.patient_name,
            "soap_note": data.soap_note,
            "icd10_codes": data.icd10_codes,
            "date": "2026-06-24" # Simulating current date
        }
        
        # Add to saved notes
        if "saved_notes" not in db:
            db["saved_notes"] = []
        db["saved_notes"].append(new_note)
        
        # Save back to file
        with open(EHR_DB_PATH, "w") as f:
            json.dump(db, f, indent=2)
            
        return {"success": True, "message": "Clinical note saved successfully to EHR."}
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Saving note failed: {str(e)}")

@app.get("/api/history")
async def get_saved_notes():
    """
    Retrieves all previously saved SOAP notes from ehr_db.json.
    """
    try:
        db = load_ehr_db()
        return {"success": True, "notes": db.get("saved_notes", [])}
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Fetching history failed: {str(e)}")

# Mount the static files folder (public) to serve index.html at root
# Create public directory if it doesn't exist yet
public_dir = os.path.join(os.path.dirname(__file__), "public")
if not os.path.exists(public_dir):
    os.makedirs(public_dir)

app.mount("/", StaticFiles(directory=public_dir, html=True), name="static")

if __name__ == "__main__":
    import uvicorn
    print("Starting FastAPI Clinical Note Assistant server on http://localhost:8000")
    uvicorn.run("main:app", host="localhost", port=8000, reload=True)
