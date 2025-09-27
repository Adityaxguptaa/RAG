import streamlit as st
import os
import logging
from dotenv import load_dotenv
from youtube_transcript_api import YouTubeTranscriptApi, TranscriptsDisabled, NoTranscriptFound
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.embeddings import HuggingFaceEmbeddings
from langchain.vectorstores import Chroma
from langchain.chains import RetrievalQA
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain.schema import Document
from langchain.prompts import PromptTemplate
import re
from urllib.parse import urlparse, parse_qs
import tempfile
import shutil

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Load environment variables
load_dotenv()

# Custom CSS for better styling
def load_css():
    st.markdown("""
    <style>
    .main-header {
        font-size: 3rem;
        color: #FF0000;
        text-align: center;
        margin-bottom: 2rem;
    }
    .chat-message {
        padding: 1rem;
        border-radius: 0.5rem;
        margin-bottom: 1rem;
        border-left: 4px solid #FF0000;
    }
    .user-message {
        background-color: #f0f2f6;
        border-left-color: #0084ff;
    }
    .bot-message {
        background-color: #ffffff;
        border-left-color: #ff4b4b;
    }
    .video-info {
        background-color: #f8f9fa;
        padding: 1rem;
        border-radius: 0.5rem;
        margin: 1rem 0;
    }
    </style>
    """, unsafe_allow_html=True)

def extract_video_id(url):
    """Extract YouTube video ID from various URL formats"""
    try:
        # Remove whitespace
        url = url.strip()
        
        # Different YouTube URL patterns
        patterns = [
            r'(?:youtube\.com\/watch\?v=|youtu\.be\/|youtube\.com\/embed\/)([a-zA-Z0-9_-]{11})',
            r'youtube\.com\/v\/([a-zA-Z0-9_-]{11})',
            r'^([a-zA-Z0-9_-]{11})$'  # Direct video ID
        ]
        
        for pattern in patterns:
            match = re.search(pattern, url)
            if match:
                return match.group(1)
        
        return None
    except Exception as e:
        logger.error(f"Error extracting video ID: {e}")
        return None

def get_video_info(video_id):
    """Get basic video information"""
    try:
        # This is a simple approach - in production, you might want to use YouTube Data API
        title = f"YouTube Video: {video_id}"
        thumbnail_url = f"https://img.youtube.com/vi/{video_id}/maxresdefault.jpg"
        return title, thumbnail_url
    except Exception as e:
        logger.error(f"Error getting video info: {e}")
        return f"Video ID: {video_id}", f"https://img.youtube.com/vi/{video_id}/maxresdefault.jpg"

def get_youtube_transcript(video_id):
    """Fetch YouTube transcript with better error handling"""
    try:
        # Try to get transcript in English first, then any available language
        try:
            transcript = YouTubeTranscriptApi.get_transcript(video_id, languages=['en'])
        except:
            # If English not available, try any available language
            transcript_list = YouTubeTranscriptApi.list_transcripts(video_id)
            transcript = transcript_list.find_transcript(['en']).fetch()
            if not transcript:
                # Get any available transcript
                available_transcripts = list(transcript_list)
                if available_transcripts:
                    transcript = available_transcripts[0].fetch()
                else:
                    return None, "No transcripts available for this video"
        
        # Combine transcript text
        full_transcript = " ".join([item['text'] for item in transcript])
        
        if not full_transcript.strip():
            return None, "Transcript is empty"
        
        return full_transcript, None
        
    except TranscriptsDisabled:
        return None, "Transcripts are disabled for this video"
    except NoTranscriptFound:
        return None, "No transcript found for this video"
    except Exception as e:
        logger.error(f"Error fetching transcript: {e}")
        return None, f"Error fetching transcript: {str(e)}"

@st.cache_resource
def load_embeddings():
    """Load embeddings model with caching"""
    try:
        embeddings = HuggingFaceEmbeddings(
            model_name="sentence-transformers/all-MiniLM-L6-v2",
            model_kwargs={'device': 'cpu'},
            encode_kwargs={'normalize_embeddings': True}
        )
        return embeddings
    except Exception as e:
        logger.error(f"Error loading embeddings: {e}")
        st.error(f"Error loading embeddings model: {e}")
        return None

def create_vector_store(text, video_id):
    """Create vector store from text using HuggingFace embeddings"""
    try:
        # Split text into chunks
        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=1000,
            chunk_overlap=200,
            length_function=len,
            separators=["\n\n", "\n", ". ", " ", ""]
        )
        chunks = text_splitter.split_text(text)
        
        if not chunks:
            return None, "No text chunks created"
        
        # Create documents with metadata
        documents = [
            Document(
                page_content=chunk, 
                metadata={"video_id": video_id, "chunk_id": i}
            ) 
            for i, chunk in enumerate(chunks)
        ]
        
        # Load embeddings
        embeddings = load_embeddings()
        if not embeddings:
            return None, "Failed to load embeddings model"
        
        # Create vector store with unique collection name
        collection_name = f"youtube_{video_id}"
        persist_directory = f"./chroma_db_{video_id}"
        
        vectorstore = Chroma.from_documents(
            documents=documents,
            embedding=embeddings,
            collection_name=collection_name,
            persist_directory=persist_directory
        )
        
        return vectorstore, None
        
    except Exception as e:
        logger.error(f"Error creating vector store: {e}")
        return None, f"Error creating vector store: {str(e)}"

def create_qa_chain(vectorstore, google_api_key):
    """Create QA chain using Gemini model and vector store"""
    try:
        # Initialize Gemini model
        llm = ChatGoogleGenerativeAI(
            model="gemini-pro",
            google_api_key=google_api_key,
            temperature=0.1,
            convert_system_message_to_human=True
        )
        
        # Custom prompt template
        prompt_template = """
        You are a helpful AI assistant that answers questions about YouTube video content based on the provided transcript.
        
        Context from the video transcript:
        {context}
        
        Question: {question}
        
        Instructions:
        - Provide accurate and detailed answers based only on the information in the transcript
        - If the information is not available in the transcript, clearly state that
        - Include relevant quotes from the transcript when helpful
        - Keep your answers concise but informative
        - If asked about specific timestamps, note that exact timing information may not be available
        
        Answer:
        """
        
        PROMPT = PromptTemplate(
            template=prompt_template,
            input_variables=["context", "question"]
        )
        
        # Create retrieval QA chain
        qa_chain = RetrievalQA.from_chain_type(
            llm=llm,
            chain_type="stuff",
            retriever=vectorstore.as_retriever(
                search_type="similarity",
                search_kwargs={"k": 4}
            ),
            chain_type_kwargs={"prompt": PROMPT},
            return_source_documents=True
        )
        
        return qa_chain, None
        
    except Exception as e:
        logger.error(f"Error creating QA chain: {e}")
        return None, f"Error creating QA chain: {str(e)}"

def main():
    st.set_page_config(
        page_title="YouTube RAG Chatbot",
        page_icon="🎥",
        layout="wide",
        initial_sidebar_state="expanded"
    )
    
    load_css()
    
    # Header
    st.markdown('<h1 class="main-header">🎥 YouTube RAG Chatbot</h1>', unsafe_allow_html=True)
    st.markdown("### Ask questions about YouTube videos using AI-powered transcript analysis!")
    
    # Sidebar for configuration
    with st.sidebar:
        st.header("⚙️ Configuration")
        
        # Google API Key input
        google_api_key = st.text_input(
            "🔑 Google API Key",
            type="password",
            value=os.getenv("GOOGLE_API_KEY", ""),
            help="Enter your Google API key for Gemini model. Get it from Google AI Studio."
        )
        
        if not google_api_key:
            st.error("❌ Please enter your Google API Key to proceed.")
            st.info("Get your API key from [Google AI Studio](https://makersuite.google.com/app/apikey)")
            st.stop()
        
        st.divider()
        
        # YouTube URL input
        st.header("🎬 YouTube Video")
        youtube_url = st.text_input(
            "YouTube URL or Video ID",
            placeholder="https://www.youtube.com/watch?v=VIDEO_ID",
            help="Enter a YouTube URL or video ID"
        )
        
        # Supported formats info
        with st.expander("ℹ️ Supported URL Formats"):
            st.code("""
• https://www.youtube.com/watch?v=VIDEO_ID
• https://youtu.be/VIDEO_ID  
• https://www.youtube.com/embed/VIDEO_ID
• VIDEO_ID (11 characters)
            """)
        
        # Processing options
        st.divider()
        st.header("🔧 Processing Options")
        
        clear_cache = st.button("🗑️ Clear Vector Store Cache", help="Clear stored embeddings for all videos")
        if clear_cache:
            # Clear all chroma databases
            import glob
            for db_dir in glob.glob("./chroma_db_*"):
                if os.path.exists(db_dir):
                    shutil.rmtree(db_dir)
            st.success("Cache cleared!")
            st.rerun()
    
    # Main content area
    if youtube_url:
        video_id = extract_video_id(youtube_url)
        
        if not video_id:
            st.error("❌ Invalid YouTube URL or Video ID. Please check the format.")
            return
        
        # Create two columns
        col1, col2 = st.columns([1, 2])
        
        with col1:
            st.header("📹 Video Processing")
            
            # Get video info
            title, thumbnail_url = get_video_info(video_id)
            
            # Display video info
            st.markdown(f'<div class="video-info"><h4>{title}</h4></div>', unsafe_allow_html=True)
            
            try:
                st.image(thumbnail_url, caption="Video Thumbnail", use_column_width=True)
            except:
                st.info("Could not load thumbnail")
            
            # Video ID display
            st.code(f"Video ID: {video_id}")
            
            # Process transcript button
            process_button = st.button("📝 Process Video Transcript", type="primary", use_container_width=True)
            
            if process_button:
                with st.status("Processing video...", expanded=True) as status:
                    # Step 1: Fetch transcript
                    st.write("🔍 Fetching transcript...")
                    transcript, error = get_youtube_transcript(video_id)
                    
                    if error:
                        st.error(f"❌ {error}")
                        status.update(label="❌ Processing failed", state="error")
                        return
                    
                    if not transcript:
                        st.error("❌ No transcript available for this video")
                        status.update(label="❌ Processing failed", state="error")
                        return
                    
                    st.write("✅ Transcript fetched successfully!")
                    
                    # Step 2: Create vector store
                    st.write("🔄 Creating vector embeddings...")
                    vectorstore, error = create_vector_store(transcript, video_id)
                    
                    if error:
                        st.error(f"❌ {error}")
                        status.update(label="❌ Processing failed", state="error")
                        return
                    
                    st.write("✅ Vector store created!")
                    
                    # Step 3: Setup QA chain
                    st.write("🤖 Setting up AI model...")
                    qa_chain, error = create_qa_chain(vectorstore, google_api_key)
                    
                    if error:
                        st.error(f"❌ {error}")
                        status.update(label="❌ Processing failed", state="error")
                        return
                    
                    # Store in session state
                    st.session_state.transcript = transcript
                    st.session_state.video_id = video_id
                    st.session_state.vectorstore = vectorstore
                    st.session_state.qa_chain = qa_chain
                    st.session_state.video_title = title
                    
                    status.update(label="✅ Video processed successfully!", state="complete")
                    st.balloons()
            
            # Show transcript preview if available
            if 'transcript' in st.session_state and st.session_state.video_id == video_id:
                with st.expander("📄 Transcript Preview"):
                    transcript_preview = st.session_state.transcript[:1500] + "..." if len(st.session_state.transcript) > 1500 else st.session_state.transcript
                    st.text_area(
                        "Transcript",
                        value=transcript_preview,
                        height=300,
                        disabled=True,
                        key="transcript_preview"
                    )
                    
                    # Show word count
                    word_count = len(st.session_state.transcript.split())
                    st.caption(f"📊 Word count: {word_count:,} words")
        
        with col2:
            st.header("💬 Chat Interface")
            
            # Check if QA chain is ready for this video
            if ('qa_chain' not in st.session_state or 
                'video_id' not in st.session_state or 
                st.session_state.video_id != video_id):
                st.info("👈 Please process the video transcript first to start chatting!")
            else:
                # Initialize chat history for this video
                chat_key = f"chat_history_{video_id}"
                if chat_key not in st.session_state:
                    st.session_state[chat_key] = []
                
                # Display current video info
                st.success(f"🎯 Chatting about: {st.session_state.get('video_title', f'Video {video_id}')}")
                
                # Create chat container
                chat_container = st.container()
                
                with chat_container:
                    # Display chat history
                    for i, (question, answer) in enumerate(st.session_state[chat_key]):
                        # User message
                        st.markdown(f"""
                        <div class="chat-message user-message">
                            <strong>🙋 You:</strong> {question}
                        </div>
                        """, unsafe_allow_html=True)
                        
                        # Bot message  
                        st.markdown(f"""
                        <div class="chat-message bot-message">
                            <strong>🤖 Assistant:</strong> {answer}
                        </div>
                        """, unsafe_allow_html=True)
                
                # Chat input area
                st.markdown("---")
                
                # Suggested questions
                if not st.session_state[chat_key]:  # Show only if no chat history
                    st.markdown("**💡 Suggested Questions:**")
                    col_q1, col_q2 = st.columns(2)
                    
                    with col_q1:
                        if st.button("What is this video about?", key="q1"):
                            st.session_state.suggested_question = "What is this video about?"
                        if st.button("What are the key points?", key="q2"):
                            st.session_state.suggested_question = "What are the key points discussed in this video?"
                    
                    with col_q2:
                        if st.button("Can you summarize it?", key="q3"):
                            st.session_state.suggested_question = "Can you provide a summary of this video?"
                        if st.button("What did I learn?", key="q4"):
                            st.session_state.suggested_question = "What are the main things someone would learn from this video?"
                
                # Text input for questions
                user_question = st.text_input(
                    "Ask a question about the video:",
                    placeholder="What is the main topic discussed in this video?",
                    value=st.session_state.get('suggested_question', ''),
                    key="user_input"
                )
                
                # Clear suggested question after using it
                if 'suggested_question' in st.session_state:
                    del st.session_state.suggested_question
                
                # Action buttons
                col_send, col_clear, col_export = st.columns([2, 1, 1])
                
                with col_send:
                    send_button = st.button("💬 Send Question", type="primary", use_container_width=True)
                
                with col_clear:
                    clear_button = st.button("🗑️ Clear Chat", use_container_width=True)
                
                with col_export:
                    if st.session_state[chat_key]:
                        # Create export data
                        export_data = f"# Chat History - {st.session_state.get('video_title', f'Video {video_id}')}\n\n"
                        for q, a in st.session_state[chat_key]:
                            export_data += f"**Q:** {q}\n\n**A:** {a}\n\n---\n\n"
                        
                        st.download_button(
                            "📥 Export",
                            data=export_data,
                            file_name=f"chat_history_{video_id}.md",
                            mime="text/markdown",
                            use_container_width=True
                        )
                
                # Handle button actions
                if send_button and user_question.strip():
                    with st.spinner("🤔 Thinking..."):
                        try:
                            # Get answer from QA chain
                            result = st.session_state.qa_chain({"query": user_question})
                            answer = result['result']
                            
                            # Add to chat history
                            st.session_state[chat_key].append((user_question, answer))
                            
                            # Rerun to update chat display
                            st.rerun()
                            
                        except Exception as e:
                            st.error(f"❌ Error generating answer: {str(e)}")
                            logger.error(f"QA chain error: {e}")
                
                if clear_button:
                    st.session_state[chat_key] = []
                    st.success("Chat history cleared!")
                    st.rerun()
    
    else:
        # Welcome message when no URL is provided
        st.info("👆 Please enter a YouTube URL in the sidebar to get started!")
        
        # Feature showcase
        col1, col2, col3 = st.columns(3)
        
        with col1:
            st.markdown("""
            ### 🎥 Video Analysis
            - Extract transcripts automatically
            - Support for multiple languages
            - Handle various YouTube URL formats
            """)
        
        with col2:
            st.markdown("""
            ### 🤖 AI-Powered Chat
            - Google Gemini AI integration
            - Context-aware responses
            - Semantic search capabilities
            """)
        
        with col3:
            st.markdown("""
            ### 💾 Smart Storage
            - Vector database caching
            - Fast retrieval system
            - Chat history export
            """)
    
    # Footer
    st.markdown("---")
    st.markdown("""
    <div style="text-align: center; color: #666;">
        Built with ❤️ using Streamlit, LangChain, Google Gemini AI & HuggingFace Embeddings
    </div>
    """, unsafe_allow_html=True)

if __name__ == "__main__":
    main()