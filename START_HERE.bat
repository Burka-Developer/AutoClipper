@echo off
cd /d "%~dp0"
echo Starting Clipping Engine (Gemini / Groq Agentic Clipping System)...
start "" "http://127.0.0.1:8787"
"%~dp0.venv\Scripts\python.exe" -m uvicorn app.main:app --host 127.0.0.1 --port 8787
pause
