@echo off
echo ====================================================
echo   Starting SIH1607 Smart Traffic Management System...
echo ====================================================
call conda activate traffic_env 2>nul || call venv\Scripts\activate 2>nul
streamlit run app.py
pause