// ==========================================
// AURA CLINICAL SCRIBE FRONTEND CONTROLLER
// ==========================================

const API_BASE = ""; // Empty string since frontend is served from root of FastAPI

// DOM Elements
const btnLoadMock = document.getElementById("btn-load-mock");
const btnRunAgent = document.getElementById("btn-run-agent");
const btnSaveNote = document.getElementById("btn-save-note");
const patientNameInput = document.getElementById("patient-name");
const transcriptInput = document.getElementById("transcript-input");
const consoleLogs = document.getElementById("console-logs");
const savedNotesList = document.getElementById("saved-notes-list");


// SOAP Textareas
const taChiefComplaint = document.getElementById("soap-chief-complaint");
const icd10Container = document.getElementById("icd10-codes-container");
const taSubjective = document.getElementById("soap-subjective");
const taObjective = document.getElementById("soap-objective");
const taAssessment = document.getElementById("soap-assessment");
const taPlan = document.getElementById("soap-plan");

// Quality Alerts Container
const alertsContainer = document.getElementById("quality-alerts-container");

// Modal Elements
const viewNoteModal = document.getElementById("view-note-modal");
const btnCloseModal = document.getElementById("btn-close-modal");
const modalPatientTitle = document.getElementById("modal-patient-title");
const modalCC = document.getElementById("modal-cc");
const modalS = document.getElementById("modal-s");
const modalO = document.getElementById("modal-o");
const modalA = document.getElementById("modal-a");
const modalP = document.getElementById("modal-p");
const modalIcd10 = document.getElementById("modal-icd10");

// State Variables
let currentAnalysisResult = null;
let savedNotesHistory = [];

// ==========================================
// 1. INITIALIZATION & RECOVERY
// ==========================================
window.addEventListener("DOMContentLoaded", () => {
    fetchHistory();
});

// Write to Scribe Terminal Console
function writeConsole(text, type = "system") {
    const line = document.createElement("div");
    line.className = `console-line ${type}-line`;
    
    // Formatting timestamps
    const now = new Date();
    const timeStr = now.toTimeString().split(" ")[0];
    
    // Set text prefix based on type
    let prefix = "[SYSTEM]";
    if (type === "agent") prefix = "[AGENT]";
    if (type === "tool") prefix = "[TOOL]";
    if (type === "success") prefix = "[SUCCESS]";
    
    line.textContent = `[${timeStr}] ${prefix} ${text}`;
    consoleLogs.appendChild(line);
    consoleLogs.scrollTop = consoleLogs.scrollHeight;
}

// Clear Terminal
function clearConsole() {
    consoleLogs.innerHTML = "";
}

// ==========================================
// 2. DEMO DATA HANDLING
// ==========================================
btnLoadMock.addEventListener("click", () => {
    patientNameInput.value = "John Doe";
    transcriptInput.value = "Patient John Doe presented today with a chief complaint of severe lower back pain for 3 days. He has a history of lumbar strain. BP was 130/85, heart rate 72. Lungs are clear on examination. Diagnosis is Lumbar Radiculopathy. I'm prescribing Ibuprofen 800mg every 8 hours for pain. Ordered a lumbar spine X-ray. Patient should follow up in 2 weeks.";
    writeConsole("Demo unstructured notes loaded. Ready for analysis.", "system");
});

// ==========================================
// 3. RUN LANGGRAPH AGENT SCRIBE
// ==========================================
btnRunAgent.addEventListener("click", async (e) => {
    e.preventDefault();
    
    const patientName = patientNameInput.value.trim();
    const transcript = transcriptInput.value.trim();
    
    if (!patientName || !transcript) {
        alert("Please enter patient name and transcript/audio file.");
        return;
    }
    
    // Disable inputs & enable loading states
    btnRunAgent.disabled = true;
    btnRunAgent.querySelector(".btn-text").textContent = "Analyzing Graph...";
    btnSaveNote.disabled = true;
    
    clearConsole();
    writeConsole("Initializing LangGraph agent flow...", "system");
    
    try {
        const response = await fetch(`${API_BASE}/api/analyze`, {
            method: "POST",
            headers: {
                "Content-Type": "application/json"
            },
            body: JSON.stringify({
                patient_name: patientName,
                transcript: transcript
            })
        });
        
        if (!response.ok) {
            throw new Error(`Server returned error status ${response.status}`);
        }
        
        const data = await response.json();
        
        if (data.success) {
            // Animate console log streams with a delay to simulate real-time reasoning
            animateLogs(data.logs, () => {
                // Once logs finish printing:
                taChiefComplaint.value = data.soap_note.chief_complaint || "";
                currentAnalysisResult = data;
                renderIcd10Codes(data.icd10_codes)
                // 1. Populate SOAP notes
                taSubjective.value = data.soap_note.subjective || "";
                taObjective.value = data.soap_note.objective || "";
                taAssessment.value = data.soap_note.assessment || "";
                taPlan.value = data.soap_note.plan || "";
                
                // 2. Render alerts
                renderQualityAlerts(data.alerts);
                
                // 3. Enable buttons
                btnSaveNote.disabled = false;
                btnRunAgent.disabled = false;
                btnRunAgent.querySelector(".btn-text").textContent = "Run Agent Scribe";
                writeConsole("SOAP note generated successfully. Ready for clinical review.", "success");
            });
        } else {
            throw new Error("API returned failure status");
        }
    } catch (err) {
        console.error(err);
        writeConsole(`Error during agent execution: ${err.message}`, "system");
        btnRunAgent.disabled = false;
        btnRunAgent.querySelector(".btn-text").textContent = "Run Agent Scribe";
    }
});

// Simulated Log Stream Animation
function animateLogs(logs, callback) {
    let index = 0;
    
    function printNext() {
        if (index < logs.length) {
            const logStr = logs[index];
            
            // Categorize logs to match colors
            let type = "system";
            if (logStr.toLowerCase().includes("decides to call tool")) {
                type = "agent";
            } else if (logStr.toLowerCase().includes("returned:") || logStr.toLowerCase().includes("tool '")) {
                type = "tool";
            } else if (logStr.toLowerCase().includes("complete") || logStr.toLowerCase().includes("success")) {
                type = "success";
            }
            
            writeConsole(logStr, type);
            index++;
            
            // Adjust delay for smooth execution appearance (300ms)
            setTimeout(printNext, 300);
        } else {
            if (callback) callback();
        }
    }
    
    printNext();
}

// Render Quality Alerts Panel
function renderQualityAlerts(alerts) {
    alertsContainer.innerHTML = "";
    
    if (!alerts || alerts.length === 0) {
        const successCard = document.createElement("div");
        successCard.className = "audit-success";
        successCard.innerHTML = `
            <svg width="18" height="18" fill="none" stroke="currentColor" stroke-width="2.5" viewBox="0 0 24 24">
                <path stroke-linecap="round" stroke-linejoin="round" d="M9 12l2 2 4-4m6 2a9 9 0 11-18 0 9 9 0 0118 0z"></path>
            </svg>
            <span>All clinical completeness audits passed! No issues detected.</span>
        `;
        alertsContainer.appendChild(successCard);
        return;
    }
    
    alerts.forEach(alert => {
        const card = document.createElement("div");
        card.className = `audit-alert severity-${alert.severity.toLowerCase()}`;
        
        card.innerHTML = `
            <span class="badge">${alert.severity}</span>
            <div class="alert-content">
                <span class="alert-category">${alert.category}</span>
                <span class="alert-desc">${alert.description}</span>
            </div>
        `;
        alertsContainer.appendChild(card);
    });
}

// ==========================================
// 4. SAVE COMPLETED NOTE TO EHR
// ==========================================
btnSaveNote.addEventListener("click", async () => {
    const patientName = patientNameInput.value.trim();
    
    // Get currently edited values from textareas (human-in-the-loop approved)
    const soapNote = {
        chief_complaint: taChiefComplaint.value.trim(),
        subjective: taSubjective.value.trim(),
        objective: taObjective.value.trim(),
        assessment: taAssessment.value.trim(),
        plan: taPlan.value.trim()
    };
    
    if (!soapNote.chief_complaint && !soapNote.subjective && !soapNote.objective && !soapNote.assessment && !soapNote.plan) {
        alert("Please generate or enter SOAP note text before saving.");
        return;
    }
    
    btnSaveNote.disabled = true;
    btnSaveNote.textContent = "Saving to EHR...";
    
    try {
        const response = await fetch(`${API_BASE}/api/save`, {
            method: "POST",
            headers: {
                "Content-Type": "application/json"
            },
            body: JSON.stringify({
                patient_name: patientName,
                soap_note: soapNote,
                icd10_codes: currentAnalysisResult ? currentAnalysisResult.icd10_codes : []
            })
        });
        
        if (!response.ok) throw new Error("Saving note failed on server");
        
        const data = await response.json();
        
        if (data.success) {
            writeConsole(`Clinical SOAP note saved successfully to EHR file.`, "success");
            btnSaveNote.textContent = "Approve & Save to EHR Database";
            
            // Refresh sidebar list
            fetchHistory();
        }
    } catch (err) {
        console.error(err);
        writeConsole(`Error saving note: ${err.message}`, "system");
        btnSaveNote.disabled = false;
        btnSaveNote.textContent = "Approve & Save to EHR Database";
    }
});

// ==========================================
// 5. EHR HISTORY LIST & DETAILS VIEW
// ==========================================
async function fetchHistory() {
    try {
        const response = await fetch(`${API_BASE}/api/history`);
        if (!response.ok) throw new Error("History fetch failed");
        
        const data = await response.json();
        if (data.success) {
            savedNotesHistory = data.notes;
            renderHistoryList();
        }
    } catch (err) {
        console.error("Failed to load history list:", err);
    }
}

function renderHistoryList() {
    savedNotesList.innerHTML = "";
    
    if (savedNotesHistory.length === 0) {
        savedNotesList.innerHTML = '<div class="empty-state">No saved notes in EHR database.</div>';
        return;
    }
    
    // Render descending (most recent first)
    savedNotesHistory.slice().reverse().forEach((note, idx) => {
        const item = document.createElement("div");
        item.className = "sidebar-item";
        
        // Find index of note in the actual global array
        const originalIndex = savedNotesHistory.length - 1 - idx;
        item.dataset.index = originalIndex;
        
        item.innerHTML = `
            <span class="patient-name">${note.patient_name}</span>
            <span class="note-date">${note.date} - SOAP File</span>
        `;
        
        item.addEventListener("click", () => showNoteDetails(originalIndex));
        savedNotesList.appendChild(item);
    });
}

function showNoteDetails(index) {
    const note = savedNotesHistory[index];
    if (!note) return;
    
    modalPatientTitle.textContent = `EHR File: ${note.patient_name}`;
    modalCC.textContent = note.soap_note.chief_complaint || "N/A";
    modalS.textContent = note.soap_note.subjective || "N/A";
    modalO.textContent = note.soap_note.objective || "N/A";
    modalA.textContent = note.soap_note.assessment || "N/A";
    modalP.textContent = note.soap_note.plan || "N/A";
    
    // Render ICD-10 codes in the details modal
    modalIcd10.innerHTML = "";
    let codes = note.icd10_codes || [];
    if (codes && !Array.isArray(codes)) {
        codes = [codes];
    }
    
    if (codes.length === 0 || (codes.length === 1 && !codes[0].code)) {
        modalIcd10.innerHTML = '<span style="color: var(--text-muted); font-size: 0.85rem;">No codes saved.</span>';
    } else {
        codes.forEach(c => {
            const card = document.createElement("div");
            card.className = "icd10-badge-card";
            card.innerHTML = `
                <span class="icd10-code">${c.code}</span>
                <span class="icd10-diagnosis">${c.diagnosis}</span>
            `;
            modalIcd10.appendChild(card);
        });
    }
    
    viewNoteModal.style.display = "flex";
    // Force reflow
    viewNoteModal.offsetHeight;
    viewNoteModal.classList.add("show");
}

// Modal Close Triggers
btnCloseModal.addEventListener("click", closeModal);
viewNoteModal.addEventListener("click", (e) => {
    if (e.target === viewNoteModal) closeModal();
});

function closeModal() {
    viewNoteModal.classList.remove("show");
    setTimeout(() => {
        viewNoteModal.style.display = "none";
    }, 250);
}
function renderIcd10Codes(codes) {
    icd10Container.innerHTML = "";
    if (!codes || codes.length === 0) {
        icd10Container.innerHTML = '<div class="empty-codes">No diagnoses matched to ICD-10 codes.</div>';
        return;
    }
    codes.forEach(c => {
        const card = document.createElement("div");
        card.className = "icd10-badge-card";
        card.innerHTML = `
            <span class="icd10-code">${c.code}</span>
            <span class="icd10-diagnosis">${c.diagnosis}</span>
        `;
        icd10Container.appendChild(card);
    });
}