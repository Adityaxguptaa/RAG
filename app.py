import streamlit as st
import os
from dotenv import load_dotenv
from youtube_transcript_api import YouTubeTranscriptApi
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.embeddings import HuggingFaceEmbeddings
from langchain.vectorstores import Chroma
from langchain.chains import RetrievalQA
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain.schema import Document
import re
from urllib.parse import urlparse, parse_qs

# Load environment variables
load_dotenv()

def extract_video_id(url):
    """Extract YouTube video ID from URL"""
    # Handle different YouTube URL formats
    if 'youtu.be/' in url:
        return url.split('youtu.be/')[-1].split('?')[0]
    elif 'youtube.com/watch' in url:
        parsed_url = urlparse(url)
        return parse_qs(parsed_url.query)['v'][0]
    elif 'youtube.com/embed/' in url:
        return url.split('youtube.com/embed/')[-1].split('?')[0]
    else:
        # Assume it's already a video ID
        return url

def get_youtube_transcript(video_id):
    """Fetch YouTube transcript using video ID"""
    try:
        transcript = YouTubeTranscriptApi.get_transcript(video_id)
        full_transcript = " ".join([item['text'] for item in transcript])
        return full_transcript
    except Exception as e:
        st.error(f"Error fetching transcript: {str(e)}")
        return None

def create_vector_store(text):
    """Create vector store from text using HuggingFace embeddings"""
    # Split text into chunks
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200,
        length_function=len,
    )
    chunks = text_splitter.split_text(text)
    
    # Create documents
    documents = [Document(page_content=chunk) for chunk in chunks]
    
    # Create embeddings
    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )
    
    # Create vector store
    vectorstore = Chroma.from_documents(
        documents=documents,
        embedding=embeddings,
        persist_directory="./chroma_db"
    )
    
    return vectorstore

def create_qa_chain(vectorstore, google_api_key):
    """Create QA chain using Gemini model and vector store"""
    # Initialize Gemini model
    llm = ChatGoogleGenerativeAI(
        model="gemini-pro",
        google_api_key=google_api_key,
        temperature=0.1
    )
    
    # Create retrieval QA chain
    qa_chain = RetrievalQA.from_chain_type(
        llm=llm,
        chain_type="stuff",
        retriever=vectorstore.as_retriever(search_kwargs={"k": 3}),
        return_source_documents=True
    )
    
    return qa_chain

def main():
    st.set_page_config(
        page_title="YouTube RAG Chatbot",
        page_icon="🎥",
        layout="wide"
    )
    
    st.title("🎥 YouTube RAG Chatbot")
    st.markdown("Ask questions about YouTube videos using AI-powered transcript analysis!")
    
    # Sidebar for configuration
    with st.sidebar:
        st.header("Configuration")
        
        # Google API Key input
        google_api_key = st.text_input(
            "Google API Key",
            type="password",
            value=os.getenv("GOOGLE_API_KEY", ""),
            help="Enter your Google API key for Gemini model"
        )
        
        if not google_api_key:
            st.error("Please enter your Google API Key to proceed.")
            st.stop()
        
        st.divider()
        
        # YouTube URL input
        st.header("YouTube Video")
        youtube_url = st.text_input(
            "YouTube URL or Video ID",
            placeholder="https://www.youtube.com/watch?v=VIDEO_ID",
            help="Enter a YouTube URL or video ID"
        )
    
    # Main content area
    col1, col2 = st.columns([1, 2])
    
    with col1:
        st.header("Video Processing")
        
        if youtube_url:
            try:
                video_id = extract_video_id(youtube_url)
                st.success(f"Video ID: {video_id}")
                
                # Display video thumbnail
                thumbnail_url = f"https://img.youtube.com/vi/{video_id}/maxresdefault.jpg"
                st.image(thumbnail_url, caption="Video Thumbnail", use_column_width=True)
                
                # Process transcript button
                if st.button("📝 Process Video Transcript", type="primary"):
                    with st.spinner("Fetching transcript..."):
                        transcript = get_youtube_transcript(video_id)
                    
                    if transcript:
                        st.success("Transcript fetched successfully!")
                        
                        # Store transcript in session state
                        st.session_state.transcript = transcript
                        st.session_state.video_id = video_id
                        
                        with st.spinner("Creating vector store..."):
                            vectorstore = create_vector_store(transcript)
                            st.session_state.vectorstore = vectorstore
                        
                        with st.spinner("Setting up QA chain..."):
                            qa_chain = create_qa_chain(vectorstore, google_api_key)
                            st.session_state.qa_chain = qa_chain
                        
                        st.success("✅ Video processed successfully! You can now ask questions.")
                        
                        # Show transcript preview
                        with st.expander("📄 View Transcript Preview"):
                            st.text_area(
                                "Transcript",
                                value=transcript[:1000] + "..." if len(transcript) > 1000 else transcript,
                                height=200,
                                disabled=True
                            )
            
            except Exception as e:
                st.error(f"Error processing video: {str(e)}")
    
    with col2:
        st.header("Chat Interface")
        
        # Check if QA chain is ready
        if 'qa_chain' not in st.session_state:
            st.info("👈 Please process a YouTube video first to start chatting!")
        else:
            # Initialize chat history
            if 'chat_history' not in st.session_state:
                st.session_state.chat_history = []
            
            # Display chat history
            for i, (question, answer) in enumerate(st.session_state.chat_history):
                with st.container():
                    st.markdown(f"**🙋 You:** {question}")
                    st.markdown(f"**🤖 Assistant:** {answer}")
                    st.divider()
            
            # Chat input
            user_question = st.text_input(
                "Ask a question about the video:",
                placeholder="What is the main topic discussed in this video?",
                key="user_input"
            )
            
            col_send, col_clear = st.columns([1, 1])
            
            with col_send:
                if st.button("💬 Send", type="primary"):
                    if user_question:
                        with st.spinner("Thinking..."):
                            try:
                                # Get answer from QA chain
                                result = st.session_state.qa_chain({"query": user_question})
                                answer = result['result']
                                
                                # Add to chat history
                                st.session_state.chat_history.append((user_question, answer))
                                
                                # Clear input by rerunning
                                st.rerun()
                                
                            except Exception as e:
                                st.error(f"Error generating answer: {str(e)}")
            
            with col_clear:
                if st.button("🗑️ Clear Chat"):
                    st.session_state.chat_history = []
                    st.rerun()
    
    # Footer
    st.markdown("---")
    st.markdown(
        "Built with ❤️ using Streamlit, LangChain, Gemini AI, and HuggingFace Embeddings"
    )

if __name__ == "__main__":
    main()