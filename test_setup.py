"""
Test script to verify all dependencies are installed correctly
"""
import sys

def test_imports():
    """Test all required imports"""
    try:
        print("Testing imports...")
        
        import streamlit
        print(f"✅ Streamlit: {streamlit.__version__}")
        
        import langchain
        print(f"✅ LangChain: {langchain.__version__}")
        
        from langchain_google_genai import ChatGoogleGenerativeAI
        print("✅ LangChain Google GenAI: OK")
        
        from sentence_transformers import SentenceTransformer
        print("✅ Sentence Transformers: OK")
        
        from youtube_transcript_api import YouTubeTranscriptApi
        print("✅ YouTube Transcript API: OK")
        
        import chromadb
        print(f"✅ ChromaDB: {chromadb.__version__}")
        
        from dotenv import load_dotenv
        print("✅ Python-dotenv: OK")
        
        import google.generativeai as genai
        print("✅ Google GenerativeAI: OK")
        
        print("\n🎉 All dependencies installed successfully!")
        return True
        
    except ImportError as e:
        print(f"❌ Import error: {e}")
        return False
    except Exception as e:
        print(f"❌ Unexpected error: {e}")
        return False

def test_basic_functionality():
    """Test basic functionality without API keys"""
    try:
        print("\nTesting basic functionality...")
        
        # Test YouTube video ID extraction
        from urllib.parse import urlparse, parse_qs
        import re
        
        def extract_video_id(url):
            patterns = [
                r'(?:youtube\.com\/watch\?v=|youtu\.be\/|youtube\.com\/embed\/)([a-zA-Z0-9_-]{11})',
                r'^([a-zA-Z0-9_-]{11})$'
            ]
            for pattern in patterns:
                match = re.search(pattern, url)
                if match:
                    return match.group(1)
            return None
        
        test_urls = [
            "https://www.youtube.com/watch?v=dQw4w9WgXcQ",
            "https://youtu.be/dQw4w9WgXcQ",
            "dQw4w9WgXcQ"
        ]
        
        for url in test_urls:
            video_id = extract_video_id(url)
            if video_id == "dQw4w9WgXcQ":
                print(f"✅ Video ID extraction: {url} -> {video_id}")
            else:
                print(f"❌ Video ID extraction failed: {url}")
                return False
        
        # Test text splitter
        from langchain.text_splitter import RecursiveCharacterTextSplitter
        
        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=100,
            chunk_overlap=20,
            length_function=len,
        )
        
        test_text = "This is a test. " * 20
        chunks = text_splitter.split_text(test_text)
        
        if len(chunks) > 1:
            print(f"✅ Text splitting: Created {len(chunks)} chunks")
        else:
            print("❌ Text splitting failed")
            return False
        
        print("✅ Basic functionality tests passed!")
        return True
        
    except Exception as e:
        print(f"❌ Functionality test error: {e}")
        return False

if __name__ == "__main__":
    print("=" * 50)
    print("YouTube RAG Chatbot - Dependency Test")
    print("=" * 50)
    
    imports_ok = test_imports()
    if imports_ok:
        functionality_ok = test_basic_functionality()
        if functionality_ok:
            print("\n🎉 All tests passed! The application should work correctly.")
            print("\nNext steps:")
            print("1. Add your Google API key to the .env file")
            print("2. Run: streamlit run app.py")
        else:
            print("\n❌ Functionality tests failed!")
            sys.exit(1)
    else:
        print("\n❌ Import tests failed! Please install missing dependencies.")
        sys.exit(1)