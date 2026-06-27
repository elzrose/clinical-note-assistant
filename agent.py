import os
import json
from typing import TypedDict, Annotated, Sequence, List
from dotenv import load_dotenv

# LangChain and LangGraph imports
from langchain_core.messages import BaseMessage, HumanMessage, AIMessage, ToolMessage, SystemMessage
from langchain_core.tools import tool
from langchain_google_genai import ChatGoogleGenerativeAI
from langgraph.graph import StateGraph, END
from langgraph.graph.message import add_messages
from pydantic import BaseModel, Field

# Load environment variables from .env file
load_dotenv()

def load_ehr_db():
    try:
        with open(EHR_DB_PATH, "r") as f:
            return json.load(f)
    except FileNotFoundError:
        return {"patients": [], "saved_notes": []}
# ==========================================
# 1. DEFINE THE DATA SCHEMAS (Pydantic)
# ==========================================

class ClinicalNoteSchema(BaseModel):
    """Structured clinical note schema containing SOAP sections."""
    patient_name: str = Field(description="The name of the patient. If not found, return 'Unknown'.")
    chief_complaint: str = Field(description="The primary reason/symptom the patient came in for.")
    subjective: str = Field(description="Patient-reported details: symptoms, duration, history.")
    objective: str = Field(description="Measurements, vitals (BP, HR, Temp), or direct exam findings mentioned.")
    assessment: str = Field(description="Diagnoses, clinical impressions, or suspected conditions.")
    plan: str = Field(description="Next steps: Prescriptions, imaging, tests, follow-up.")

class ICD10Mapping(BaseModel):
    """ICD-10 classification code mapping."""
    diagnosis: str = Field(description="The diagnosis name.")
    code: str = Field(description="The standard ICD-10 coding (e.g. J45.909, E11.9, M54.16).")

class AlertSchema(BaseModel):
    """Quality check alert schema."""
    category: str = Field(description="Category of omission.")
    description: str = Field(description="What is missing or incomplete.")
    severity: str = Field(description="Severity: HIGH, MEDIUM, or LOW")

class QualityCheckSchema(BaseModel):
    """Quality check schema containing alerts."""
    alerts: List[AlertSchema] = Field(description="List of warning alerts.")

# ==========================================
# 2. DEFINE THE MOCK DATABASES & TOOLS
# ==========================================

# 1. Parser Tool
@tool
def parse_clinical_text(raw_text: str) -> str:
    """
    Parser Tool. Analyzes the doctor's unstructured paragraph and extracts the structured 
    sections (Chief Complaint, Subjective, Objective, Assessment, Plan) and Patient Name.
    Returns the parsed note as a JSON string.
    """
    llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash", temperature=0.1)
    structured_llm = llm.with_structured_output(ClinicalNoteSchema)
    
    prompt = (
        "You are an expert clinical documentation scribe.\n"
        "Your task is to parse the doctor's unstructured notes and place every clinical fact into "
        "its correct category (Chief Complaint, Subjective, Objective, Assessment, Plan).\n"
        "Do not invent any facts. If a category has no info, return 'Not documented'.\n\n"
        f"DOCTOR'S NOTES:\n{raw_text}\n"
    )
    result = structured_llm.invoke([HumanMessage(content=prompt)])
    
    print(f"\n[DEBUG] parse_clinical_text result type: {type(result)}")
    print(f"[DEBUG] parse_clinical_text result value: {result}\n")
    
    # Robust list handler
    if isinstance(result, list):
        result = result[0] if len(result) > 0 else {}
            
    # Handle dict with "args" key (in case it is returned as a parsed tool call dict)
    if isinstance(result, dict) and "args" in result:
        data = result["args"]
    elif hasattr(result, "model_dump"):
        data = result.model_dump()
    elif hasattr(result, "dict"):
        data = result.dict()
    else:
        data = result
        
    return json.dumps(data, indent=2)


# 2. Optimized Tool 2: Local ICD-10 Code Lookup (0 API Calls)
ICD10_DATABASE = {
    "lumbar radiculopathy": "M54.16",
    "essential hypertension": "I10",
    "hypertension": "I10",
    "asthma": "J45.909",
    "type 2 diabetes": "E11.9",
    "diabetes": "E11.9",
    "lumbar strain": "M54.5",
    "acute bronchitis": "J20.9",
    "strep throat": "J02.0",
    "asthma attack": "J45.901"
}

@tool
def lookup_icd10_code(diagnosis: str) -> str:
    """
    ICD-10 Coder Tool. Takes a clinical diagnosis and returns its official ICD-10 billing code.
    """
    diag_clean = diagnosis.strip().lower()
    code = "U07.1" # Default code for unmapped diagnosis
    
    for key, val in ICD10_DATABASE.items():
        if key in diag_clean or diag_clean in key:
            diagnosis = key.title()
            code = val
            break
            
    result = {"diagnosis": diagnosis, "code": code}
    return json.dumps(result, indent=2)


# 3. Optimized Tool 3: Local Completeness Auditor (0 API Calls)
@tool
def verify_clinical_completeness(soap_note_json: str, raw_text: str) -> str:
    """
    Quality Auditor Tool. Compares the parsed SOAP note to the doctor's original notes 
    to verify completeness and check for missing dosages, allergies, or durations.
    Returns alerts as a JSON string.
    """
    try:
        soap_note = json.loads(soap_note_json)
    except:
        soap_note = {"subjective": soap_note_json, "objective": "", "assessment": "", "plan": ""}
        
    alerts = []
    raw_lower = raw_text.lower()
    plan_lower = soap_note.get("plan", "").lower()
    subj_lower = soap_note.get("subjective", "").lower()
    
    # Check 1: Allergy Status verification
    if "allerg" not in raw_lower and "allerg" not in subj_lower:
        alerts.append({
            "category": "Allergy Verification",
            "description": "No allergy status was documented in the visit record.",
            "severity": "MEDIUM"
        })
        
    # Check 2: Medication Dosage details
    medication_keywords = ["prescrib", "tab", "daily", "mg", "pill"]
    if any(kw in plan_lower for kw in medication_keywords) or any(kw in raw_lower for kw in medication_keywords):
        if not any(d in plan_lower for d in ["mg", "mcg", "puff", "ml", "capsule", "tablet"]):
            alerts.append({
                "category": "Medication Details",
                "description": "A medication was prescribed, but dosage details (e.g. 'mg' or 'puffs') are missing in the plan.",
                "severity": "HIGH"
            })
            
    # Check 3: Follow-up Timeline
    if "follow up" not in plan_lower and "weeks" not in plan_lower and "days" not in plan_lower:
        alerts.append({
            "category": "Follow-up",
            "description": "No follow-up timeframe was specified in the plan.",
            "severity": "LOW"
        })
        
    return json.dumps({"alerts": alerts}, indent=2)


# 4. Tool 4: EHR Database Saver (0 API Calls)
EHR_DB_PATH = "ehr_db.json"

@tool
def save_structured_clinical_note(patient_name: str, structured_note_json: str, icd10_codes_json: str) -> str:
    """
    Database Saver Tool. Saves the final approved note and matched ICD-10 codes 
    to our mock EHR json database.
    """
    try:
        with open(EHR_DB_PATH, "r") as f:
            db = json.load(f)
    except FileNotFoundError:
        db = {"patients": [], "saved_notes": []}
        
    try:
        note = json.loads(structured_note_json)
    except:
        note = {"subjective": structured_note_json}
        
    try:
        codes = json.loads(icd10_codes_json)
    except:
        codes = []
        
    new_entry = {
        "patient_name": patient_name,
        "soap_note": note,
        "icd10_codes": codes,
        "date": "2026-06-24"
    }
    
    if "saved_notes" not in db:
        db["saved_notes"] = []
    db["saved_notes"].append(new_entry)
    
    with open(EHR_DB_PATH, "w") as f:
        json.dump(db, f, indent=2)
        
    return f"Success: Clinical SOAP file for '{patient_name}' saved to EHR database."

# Map the tools
tools_map = {
    "parse_clinical_text": parse_clinical_text,
    "lookup_icd10_code": lookup_icd10_code,
    "verify_clinical_completeness": verify_clinical_completeness,
    "save_structured_clinical_note": save_structured_clinical_note
}

# ==========================================
# 3. DEFINE THE LANGGRAPH AGENT FLOW
# ==========================================

class AgentState(TypedDict):
    messages: Annotated[Sequence[BaseMessage], add_messages]
    raw_text: str
    patient_name: str
    structured_note: dict
    icd10_codes: List[dict]
    alerts: List[dict]
    logs: List[str]

# Define the Agent Node (The LLM reasoning brain)
def call_agent(state: AgentState):
    llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash", temperature=0.1)
    
    tools_list = [parse_clinical_text, lookup_icd10_code, verify_clinical_completeness]
    llm_with_tools = llm.bind_tools(tools_list)
    
    system_instruction = (
        "You are an autonomous Clinical Note Scribe Agent. Your goal is to parse unstructured clinical text "
        "and organize it into a structured clinical SOAP note, find medical billing codes, and run safety audits.\n\n"
        "You have access to 3 tools to complete your work:\n"
        "1. parse_clinical_text: Call this first to separate the raw notes into Chief Complaint, Subjective, Objective, Assessment, and Plan.\n"
        "2. lookup_icd10_code: For every diagnosis found in the 'Assessment' section, call this tool to find the billing code.\n"
        "3. verify_clinical_completeness: Run this after parsing and coding to check if the note is missing critical details.\n\n"
        "Guidelines:\n"
        "- Read the doctor's raw text carefully.\n"
        "- Run tools step-by-step. Do not make assumptions.\n"
        "- Once you have run the quality check, present the final notes and code summaries to the doctor."
    )
    
    messages = [SystemMessage(content=system_instruction)] + state["messages"]
    response = llm_with_tools.invoke(messages)
    return {"messages": [response]}

# Define the Tool Execution Node
def execute_tools(state: AgentState):
    messages = state["messages"]
    last_message = messages[-1]
    
    tool_messages = []
    logs = list(state.get("logs", []))
    structured_note = state.get("structured_note", {})
    icd10_codes = list(state.get("icd10_codes", []))
    alerts = list(state.get("alerts", []))
    patient_name = state.get("patient_name", "")
    
    for tool_call in last_message.tool_calls:
        tool_name = tool_call["name"]
        tool_args = tool_call["args"]
        
        log_msg = f"Agent decides to call tool '{tool_name}' with arguments: {json.dumps(tool_args)}"
        logs.append(log_msg)
        print(log_msg)
        
        if tool_name in tools_map:
            tool_func = tools_map[tool_name]
            result = tool_func.invoke(tool_args)
            
            if tool_name == "parse_clinical_text":
                try:
                    parsed_res = json.loads(result)
                    structured_note = {
                        "chief_complaint": parsed_res.get("chief_complaint", "Not documented"),
                        "subjective": parsed_res.get("subjective", "Not documented"),
                        "objective": parsed_res.get("objective", "Not documented"),
                        "assessment": parsed_res.get("assessment", "Not documented"),
                        "plan": parsed_res.get("plan", "Not documented")
                    }
                    patient_name = parsed_res.get("patient_name", "Unknown")
                    logs.append(f"Successfully parsed clinical text for patient: '{patient_name}'.")
                except Exception as e:
                    logs.append(f"Error parsing clinical note text: {str(e)}")
                    
            elif tool_name == "lookup_icd10_code":
                try:
                    code_res = json.loads(result)
                    if not any(c["diagnosis"].lower() == code_res["diagnosis"].lower() for c in icd10_codes):
                        icd10_codes.append(code_res)
                    logs.append(f"Matched diagnosis '{code_res['diagnosis']}' to ICD-10 code '{code_res['code']}'.")
                except Exception as e:
                    logs.append(f"Error parsing ICD-10 code result: {str(e)}")
                    
            elif tool_name == "verify_clinical_completeness":
                try:
                    audit_res = json.loads(result)
                    alerts = audit_res.get("alerts", [])
                    logs.append(f"Quality check completed. Found {len(alerts)} alerts.")
                except Exception as e:
                    logs.append(f"Error parsing quality check alerts: {str(e)}")
            
            tool_messages.append(
                ToolMessage(
                    content=str(result),
                    tool_call_id=tool_call["id"],
                    name=tool_name
                )
            )
        else:
            tool_messages.append(
                ToolMessage(
                    content=f"Error: Tool '{tool_name}' not found.",
                    tool_call_id=tool_call["id"],
                    name=tool_name
                )
            )
            logs.append(f"Error: Tool '{tool_name}' was not found in map.")
            
    return {
        "messages": tool_messages,
        "logs": logs,
        "structured_note": structured_note,
        "icd10_codes": icd10_codes,
        "alerts": alerts,
        "patient_name": patient_name
    }

# Define the Routing Edge Logic
def should_continue(state: AgentState):
    messages = state["messages"]
    last_message = messages[-1]
    
    if hasattr(last_message, "tool_calls") and last_message.tool_calls:
        return "tools"
    return "end"

# ==========================================
# 4. COMPILE THE LANGGRAPH STATE MACHINE
# ==========================================

workflow = StateGraph(AgentState)

workflow.add_node("agent", call_agent)
workflow.add_node("tools", execute_tools)

workflow.set_entry_point("agent")

workflow.add_conditional_edges(
    "agent",
    should_continue,
    {
        "tools": "tools",
        "end": END
    }
)

workflow.add_edge("tools", "agent")

agent_app = workflow.compile()
