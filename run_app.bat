@echo off
cd /d "%~dp0"
call .venv\Scripts\activate.bat
python -m streamlit run src\app.py --server.headless true --server.port 8501
pause
