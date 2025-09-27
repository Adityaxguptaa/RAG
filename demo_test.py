"""
Simple demo script to test YouTube RAG functionality
Run this to verify everything works before using the full Streamlit app
"""

import os
import sys
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

def test_youtube_transcript():
    """Test YouTube transcript fetching"""
    try:
        from youtube_transcript_api import YouTubeTranscriptApi
        
        # Test with a popular video (replace with any video ID)
        video_id = "dQw4w9WgXcQ"  # Rick Roll - should have transcripts
        print(f"Testing transcript fetch for video: {video_id}")
        
        transcript = YouTubeTranscriptApi.get_transcript(video_id)
        full_transcript = " ".join([item['text'] for item in transcript[:5]])  # First 5 segments
        
        print(f"✅ Transcript fetched successfully!")
        print(f"Sample: {full_transcript[:200]}...")
        return True
        
    except Exception as e:
        print(f"❌ Transcript test failed: {e}")
        return False

def test_embeddings():
    """Test HuggingFace embeddings"""
    try:
        from langchain.embeddings import HuggingFaceEmbeddings
        
        print("Loading embeddings model...")
        embeddings = HuggingFaceEmbeddings(
            model_name="sentence-transformers/all-MiniLM-L6-v2"
        )
        
        # Test embedding
        test_text = "This is a test sentence for embedding."
        embedding = embeddings.embed_query(test_text)
        
        print(f"✅ Embeddings working! Vector dimension: {len(embedding)}")
        return True
        
    except Exception as e:
        print(f"❌ Embeddings test failed: {e}")
        return False

def test_vector_store():
    """Test ChromaDB vector store"""
    try:
        from langchain.vectorstores import Chroma
        from langchain.embeddings import HuggingFaceEmbeddings
        from langchain.schema import Document
        
        print("Testing vector store...")
        
        # Create sample documents
        documents = [
            Document(page_content="This is the first test document."),
            Document(page_content="This is the second test document about AI."),
            Document(page_content="This document discusses machine learning concepts.")
        ]
        
        embeddings = HuggingFaceEmbeddings(
            model_name="sentence-transformers/all-MiniLM-L6-v2"
        )
        
        # Create vector store
        vectorstore = Chroma.from_documents(
            documents=documents,
            embedding=embeddings,
            collection_name="test_collection"
        )
        
        # Test search
        results = vectorstore.similarity_search("AI and machine learning", k=2)
        
        print(f"✅ Vector store working! Found {len(results)} similar documents")
        for i, doc in enumerate(results):
            print(f"  {i+1}: {doc.page_content[:50]}...")
        
        return True
        
    except Exception as e:
        print(f"❌ Vector store test failed: {e}")
        return False

def test_gemini_api():
    """Test Google Gemini API"""
    try:
        google_api_key = os.getenv("GOOGLE_API_KEY")
        
        if not google_api_key or google_api_key == "your_google_api_key_here":
            print("❌ Google API key not set in .env file")
            print("Please add your API key to the .env file:")
            print("GOOGLE_API_KEY=your_actual_api_key_here")
            return False
        
        from langchain_google_genai import ChatGoogleGenerativeAI
        
        print("Testing Gemini API...")
        
        llm = ChatGoogleGenerativeAI(
            model="gemini-pro",
            google_api_key=google_api_key,
            temperature=0.1
        )
        
        # Simple test
        response = llm.invoke("Say 'Hello from Gemini!' in a single sentence.")
        
        print(f"✅ Gemini API working!")
        print(f"Response: {response.content}")
        return True
        
    except Exception as e:
        print(f"❌ Gemini API test failed: {e}")
        print("Please check your API key and internet connection")
        return False

def main():
    """Run all tests"""
    print("=" * 60)
    print("YouTube RAG Chatbot - Component Testing")
    print("=" * 60)
    
    tests = [
        ("YouTube Transcript API", test_youtube_transcript),
        ("HuggingFace Embeddings", test_embeddings),
        ("ChromaDB Vector Store", test_vector_store),
        ("Google Gemini API", test_gemini_api)
    ]
    
    results = []
    
    for test_name, test_func in tests:
        print(f"\n🧪 Testing {test_name}...")
        print("-" * 40)
        
        try:
            result = test_func()
            results.append((test_name, result))
        except Exception as e:
            print(f"❌ {test_name} failed with error: {e}")
            results.append((test_name, False))
    
    # Summary
    print("\n" + "=" * 60)
    print("TEST SUMMARY")
    print("=" * 60)
    
    passed = 0
    for test_name, result in results:
        status = "✅ PASS" if result else "❌ FAIL"
        print(f"{status}: {test_name}")
        if result:
            passed += 1
    
    print(f"\nPassed: {passed}/{len(tests)} tests")
    
    if passed == len(tests):
        print("\n🎉 All tests passed! Your setup is ready.")
        print("\nYou can now run the full application:")
        print("streamlit run app.py")
    else:
        print(f"\n⚠️  {len(tests) - passed} test(s) failed.")
        print("Please check the errors above and fix the issues.")
        
        if not any(name == "Google Gemini API" and result for name, result in results):
            print("\n💡 Tip: Make sure to set your Google API key in the .env file!")

if __name__ == "__main__":
    main()