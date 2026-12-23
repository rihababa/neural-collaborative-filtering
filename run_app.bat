@echo off
cd /d "%~dp0"
python -m pip install -r requirements_app.txt -r 03_CODE\requirements.txt
python -m streamlit run app.py
pause
