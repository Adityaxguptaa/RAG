# YouTube RAG Chatbot Setup Guide

## 📋 Complete Setup Instructions

### 1. Prerequisites
- Python 3.8 or higher
- Google API Key for Gemini AI

### 2. Quick Setup (Windows)

#### Option A: Automatic Setup
1. Double-click `setup.bat` to automatically:
   - Create virtual environment
   - Install all dependencies
   - Set up the project

#### Option B: Manual Setup
```cmd
# Navigate to project directory
cd "c:\Users\Aditya Gupta\OneDrive\Desktop\youtube_chatbot"

# Create virtual environment
python -m venv youtube_chatbot_env

# Activate virtual environment
youtube_chatbot_env\Scripts\activate.bat

# Install dependencies
pip install -r requirements.txt

# Or if that fails, try:
pip install -r requirements_simple.txt
```

### 3. Configuration

1. **Get Google API Key:**
   - Go to [Google AI Studio](https://makersuite.google.com/app/apikey)
   - Create a new API key
   - Copy the key

2. **Set up environment variables:**
   - Open `.env` file
   - Replace `your_google_api_key_here` with your actual API key:
   ```
   GOOGLE_API_KEY=YOUR_ACTUAL_API_KEY_HERE
   ```

### 4. Running the Application

#### Option A: Using batch file
```cmd
# Double-click run.bat or execute:
run.bat
```

#### Option B: Manual run
```cmd
# Activate environment (if not already active)
youtube_chatbot_env\Scripts\activate.bat

# Run the application
streamlit run app.py
```

### 5. Testing the Setup

Run the test script to verify everything is working:
```cmd
# With environment activated
python test_setup.py
```

### 6. Using the Application

1. **Enter API Key:** In the sidebar, enter your Google API key
2. **Add YouTube URL:** Paste any YouTube video URL
3. **Process Video:** Click "Process Video Transcript"
4. **Ask Questions:** Start chatting about the video content!

### 7. Supported YouTube URL Formats

- `https://www.youtube.com/watch?v=VIDEO_ID`
- `https://youtu.be/VIDEO_ID`
- `https://www.youtube.com/embed/VIDEO_ID`
- Direct video ID: `VIDEO_ID`

### 8. Features

- ✅ **Transcript Extraction:** Automatically fetches YouTube video transcripts
- ✅ **AI Chat:** Ask questions about video content using Gemini AI
- ✅ **Smart Search:** Semantic search through video transcripts
- ✅ **Vector Storage:** Efficient embedding storage with ChromaDB
- ✅ **Chat History:** Export chat conversations
- ✅ **Multiple Languages:** Support for various transcript languages

### 9. Troubleshooting

#### Common Issues:

**"No transcript available"**
- Some videos don't have transcripts
- Try videos with captions enabled

**"Invalid API Key"**
- Verify your Google API key is correct
- Ensure Gemini API is enabled for your key

**Package installation fails**
- Try using `requirements_simple.txt` instead
- Update pip: `python -m pip install --upgrade pip`

**Memory issues**
- Try shorter videos first
- Close other applications to free memory

#### Alternative Installation:
If you encounter issues with package versions, try installing individually:

```cmd
pip install streamlit
pip install langchain
pip install langchain-community
pip install langchain-google-genai
pip install sentence-transformers
pip install youtube-transcript-api
pip install chromadb
pip install python-dotenv
pip install google-generativeai
```

### 10. Project Structure

```
youtube_chatbot/
├── app.py                    # Main Streamlit application
├── app_enhanced.py          # Enhanced version with better UI
├── requirements.txt         # Package dependencies
├── requirements_simple.txt  # Simplified dependencies
├── .env                    # Environment variables (add your API key here)
├── .gitignore             # Git ignore file
├── setup.bat              # Windows setup script
├── run.bat                # Windows run script
├── test_setup.py          # Setup verification script
└── README.md              # Documentation
```

### 11. Advanced Usage

#### Using Enhanced Version:
```cmd
streamlit run app_enhanced.py
```
The enhanced version includes:
- Better error handling
- Improved UI/UX
- Chat history export
- Suggested questions
- Better transcript management

#### Customization:
- Modify chunk sizes in `create_vector_store()`
- Adjust AI temperature in `create_qa_chain()`
- Change embedding models in `load_embeddings()`

### 12. Development

To contribute or modify:
1. Fork the repository
2. Create feature branch
3. Make changes
4. Test with `python test_setup.py`
5. Submit pull request

---

**Need Help?** 
- Check the troubleshooting section
- Verify your API key is working
- Ensure the video has transcripts available