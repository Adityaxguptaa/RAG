@echo off
echo Activating virtual environment...
call youtube_chatbot_env\Scripts\activate.bat

echo Starting YouTube RAG Chatbot...
streamlit run app.py

pause