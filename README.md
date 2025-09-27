# YouTube RAG Chatbot

A Streamlit application that creates a RAG (Retrieval Augmented Generation) chatbot for YouTube videos using Google's Gemini AI and HuggingFace embeddings.

## Features

- 🎥 Extract transcripts from YouTube videos
- 🤖 AI-powered question answering using Google's Gemini model
- 🔍 Semantic search through video content using HuggingFace embeddings
- 💬 Interactive chat interface
- 📊 Vector database storage with ChromaDB
- 🔒 Secure API key management

## Installation

1. Clone or download this repository
2. Install the required dependencies:

```bash
pip install -r requirements.txt
```

3. Set up your environment variables:
   - Copy `.env` file and add your Google API key
   - Get your Google API key from [Google AI Studio](https://makersuite.google.com/app/apikey)

## Usage

1. Start the Streamlit app:

```bash
streamlit run app.py
```

2. Enter your Google API key in the sidebar
3. Paste a YouTube URL or video ID
4. Click "Process Video Transcript" to analyze the video
5. Start asking questions about the video content!

## Supported YouTube URL Formats

- `https://www.youtube.com/watch?v=VIDEO_ID`
- `https://youtu.be/VIDEO_ID`
- `https://www.youtube.com/embed/VIDEO_ID`
- Direct video ID: `VIDEO_ID`

## Requirements

- Python 3.8+
- Google API key for Gemini AI
- Internet connection for YouTube transcript fetching

## Technologies Used

- **Streamlit**: Web app framework
- **LangChain**: LLM application framework
- **Google Gemini**: Large language model
- **HuggingFace Transformers**: Text embeddings
- **ChromaDB**: Vector database
- **YouTube Transcript API**: Transcript extraction

## Environment Variables

Create a `.env` file with the following:

```
GOOGLE_API_KEY=your_google_api_key_here
```

## Troubleshooting

- **No transcript available**: Some videos may not have transcripts or may be private
- **API key errors**: Ensure your Google API key is valid and has access to Gemini API
- **Memory issues**: For very long videos, the app might use significant memory for processing

## License

This project is open source and available under the MIT License.