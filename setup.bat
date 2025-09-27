@echo off
echo Creating virtual environment...
python -m venv youtube_chatbot_env

echo Activating virtual environment...
call youtube_chatbot_env\Scripts\activate.bat

echo Installing requirements...
pip install -r requirements.txt

echo Setup complete!
echo.
echo To run the application:
echo 1. Activate the environment: youtube_chatbot_env\Scripts\activate.bat
echo 2. Set your Google API key in .env file
echo 3. Run: streamlit run app.py
echo.
pause