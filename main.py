import os
import io
import json
import base64
import httpx
from typing import List, Optional

from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from dotenv import load_dotenv
from PIL import Image
import PyPDF2

# Optional OCR
try:
    import pytesseract
    OCR_AVAILABLE = True
except ImportError:
    OCR_AVAILABLE = False

load_dotenv()

# --- CONFIG ---
# Ensure OLLAMA_HOST includes the port if required (e.g., http://3.109.63.164:11434)
OLLAMA_HOST = os.getenv("OLLAMA_HOST", "").rstrip("/")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL")
OLLAMA_KEY = os.getenv("OLLAMA_API_KEY")

if not OLLAMA_HOST or not OLLAMA_MODEL:
    raise RuntimeError("Check .env: OLLAMA_HOST and OLLAMA_MODEL are required.")

app = FastAPI(title="Gemma4 Chat Service")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

class ChatRequest(BaseModel):
    message: str

# --- CORE LLM LOGIC ---
async def call_llm(prompt: str):
    payload = {
        "model": OLLAMA_MODEL,
        "messages": [{"role": "user", "content": prompt}],
        "stream": False,
    }

    headers = {"Content-Type": "application/json"}
    
    # Handle Authentication
    if OLLAMA_KEY:
        if ":" in OLLAMA_KEY:
            # Handles 'apiuser1:admin@123' format
            encoded = base64.b64encode(OLLAMA_KEY.encode()).decode()
            headers["Authorization"] = f"Basic {encoded}"
        else:
            headers["Authorization"] = f"Bearer {OLLAMA_KEY}"

    async with httpx.AsyncClient(timeout=180) as client:
        try:
            # Construct the endpoint URL correctly
            url = f"{OLLAMA_HOST}/api/chat"
            
            response = await client.post(url, json=payload, headers=headers)
            
            # If not 200, it's likely an HTML error page (404, 401, 502)
            if response.status_code != 200:
                print(f"DEBUG: Status {response.status_code}")
                print(f"DEBUG: Body snippet: {response.text[:200]}")
                raise HTTPException(
                    status_code=response.status_code, 
                    detail=f"Ollama Server Error ({response.status_code})"
                )

            # Securely parse JSON
            try:
                data = response.json()
                return {"response": data.get("message", {}).get("content", "No response content.")}
            except json.JSONDecodeError:
                print(f"DEBUG: Non-JSON Body: {response.text[:500]}")
                raise HTTPException(status_code=500, detail="Received HTML instead of JSON. Check URL/Auth.")

        except httpx.RequestError as e:
            raise HTTPException(status_code=500, detail=f"Network Error: {str(e)}")

# --- ENDPOINTS ---

@app.post("/chat")
async def chat(req: ChatRequest):
    return await call_llm(req.message)

@app.post("/chat-file")
async def chat_file(file: UploadFile = File(...), message: str = Form("")):
    try:
        file_bytes = await file.read()
        content = ""

        if file.content_type.startswith("image"):
            if OCR_AVAILABLE:
                image = Image.open(io.BytesIO(file_bytes))
                content = pytesseract.image_to_string(image)
            else:
                content = "[OCR library not found on server]"
        
        elif file.content_type == "application/pdf":
            reader = PyPDF2.PdfReader(io.BytesIO(file_bytes))
            content = "\n".join([p.extract_text() or "" for p in reader.pages])
        
        else:
            content = file_bytes.decode("utf-8", errors="ignore")

        final_prompt = f"Context: {content}\n\nUser Question: {message}"
        return await call_llm(final_prompt)

    except Exception as e:
        raise HTTPException(status_code=500, detail=f"File error: {str(e)}")

if __name__ == "__main__":
    import uvicorn
    # Use direct object reference to avoid path/naming issues
    uvicorn.run(app, host="0.0.0.0", port=8000)