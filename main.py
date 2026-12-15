from dotenv import load_dotenv
load_dotenv(override=True)
import os
import io
import json
from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from fastapi.responses import HTMLResponse
from fastapi.middleware.cors import CORSMiddleware
from pypdf import PdfReader
from google import genai
from google.genai import types
from pydantic import BaseModel

app = FastAPI()

# Allow frontend requests
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# Initialize Gemini client (reads GEMINI_API_KEY from environment)
client = genai.Client (api_key=os.getenv("GEMINI_API_KEY", ""))

class ResumeAnalysis(BaseModel):
    ats_score: int
    summary_verdict: str
    matching_skills: list[str]
    missing_skills: list[str]
    strengths: list[str]
    improvements: list[str]
    rewritten_bullets: list[str]

def extract_text_from_pdf(file_bytes: bytes) -> str:
    reader = PdfReader(io.BytesIO(file_bytes))
    text = ""
    for page in reader.pages:
        extracted = page.extract_text()
        if extracted:
            text += extracted + "\n"
    return text.strip()

@app.get("/", response_class=HTMLResponse)
async def serve_frontend():
    with open("index.html", "r", encoding="utf-8") as f:
        return f.read()

@app.post("/analyze", response_model=ResumeAnalysis)
async def analyze_resume(
    resume: UploadFile = File(...),
    job_description: str = Form(...)
):
    if not resume.filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only PDF files are supported.")
    
    file_bytes = await resume.read()
    resume_text = extract_text_from_pdf(file_bytes)
    
    if not resume_text:
        raise HTTPException(status_code=400, detail="Could not extract text from this PDF.")

    prompt = f"""
    You are an expert technical recruiter and ATS (Applicant Tracking System) evaluator.
    Analyze the following Resume against the provided Job Description.
    Be strict, practical, and constructive.

    JOB DESCRIPTION:
    {job_description}

    RESUME TEXT:
    {resume_text}
    """

    try:
        response = client.models.generate_content(
            model="gemini-3.5-flash-lite",
            contents=prompt,
            config=types.GenerateContentConfig(
                response_mime_type="application/json",
                response_schema=ResumeAnalysis,
                temperature=0.3,
            ),
        )
        return json.loads(response.text)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"AI Analysis failed: {str(e)}")