import os
import datetime
import json
from dotenv import load_dotenv
import streamlit as st
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters.character import CharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_groq import ChatGroq
from langchain.memory import ConversationBufferMemory
from langchain.chains import ConversationalRetrievalChain

# ── Suppress warnings & PDF parsing noise ─────────────────────────────────
import warnings
warnings.filterwarnings("ignore")

import logging
logging.getLogger("PyPDF2").setLevel(logging.ERROR)
logging.getLogger("pdfminer").setLevel(logging.ERROR)
logging.getLogger("pypdf").setLevel(logging.ERROR)

# ── Load env ──────────────────────────────────────────────────────────────────
load_dotenv()
working_dir = os.path.dirname(os.path.abspath(__file__))

# ── Core functions ────────────────────────────────────────────────────────────
def load_document(file_path):
    loader = PyPDFLoader(file_path)
    documents = loader.load()
    return documents

def setup_vectorstore(documents):
    embeddings = HuggingFaceEmbeddings()
    text_splitter = CharacterTextSplitter(
        separator="\n",
        chunk_size=1000,
        chunk_overlap=200
    )
    doc_chunks = text_splitter.split_documents(documents)
    vectorstore = FAISS.from_documents(doc_chunks, embeddings)
    return vectorstore

def create_chain(vectorstore):
    llm = ChatGroq(
        model="llama-3.3-70b-versatile",
        temperature=0
    )
    retriever = vectorstore.as_retriever(
        search_kwargs={"k": 4}
    )
    memory = ConversationBufferMemory(
        memory_key="chat_history",
        return_messages=True,
        output_key="answer"
    )
    chain = ConversationalRetrievalChain.from_llm(
        llm=llm,
        retriever=retriever,
        chain_type="stuff",
        memory=memory,
        verbose=True,
        return_source_documents=True
    )
    return chain

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="AU RAG Engine — Chat with your PDF",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ── Custom CSS (Lil White + Lil Blue Theme + Wider Sidebar) ───────────────────
st.markdown("""
<style>
/* ========== LIL WHITE + LIL BLUE THEME ========== */
:root {
    --bg-white:     #FFFFFF;
    --bg-offwhite:  #F8FAFE;
    --pure-white:   #FFFFFF;
    --blue-50:      #F0F4FF;
    --blue-100:     #E0E8FF;
    --blue-200:     #B9CCFF;
    --blue-300:     #8AA9FF;
    --blue-400:     #5B82F5;
    --blue-500:     #3B6AEA;
    --blue-600:     #2D52B3;
    --blue-700:     #1E3A7A;
    --slate-100:    #F1F5F9;
    --slate-200:    #E2E8F0;
    --slate-300:    #CBD5E1;
    --slate-400:    #94A3B8;
    --slate-500:    #64748B;
    --slate-600:    #475569;
    --slate-700:    #334155;
    --slate-800:    #1E293B;
    --shadow-sm:    0 1px 2px 0 rgba(0, 0, 0, 0.04), 0 1px 3px 0 rgba(0, 0, 0, 0.06);
    --shadow-md:    0 4px 6px -1px rgba(0, 0, 0, 0.05), 0 2px 4px -1px rgba(0, 0, 0, 0.03);
    --shadow-lg:    0 10px 15px -3px rgba(0, 0, 0, 0.08), 0 4px 6px -2px rgba(0, 0, 0, 0.04);
    --radius:       16px;
    --radius-sm:    10px;
}

/* Main background */
.stApp {
    background: linear-gradient(135deg, var(--bg-offwhite) 0%, #F5F9FF 100%);
}

/* Hide default Streamlit elements */
#MainMenu, footer, header { visibility: hidden; }
.stDeployButton { display: none !important; }
div[data-testid="stToolbar"] { display: none !important; }

/* ========== FORCE WHITE BACKGROUNDS FOR ALL ELEMENTS ========== */
body, html, .stApp, .main, .block-container, 
div[data-testid="stFileUploader"],
div[data-testid="stFileUploader"] > div,
div[data-testid="stFileUploader"] > div > div,
[data-testid="stFileUploader"] * {
    background-color: white !important;
}

/* Fix for any black backgrounds */
div, section, main, header, footer {
    background-color: transparent !important;
}

/* ========== WIDER SIDEBAR ========== */
[data-testid="stSidebar"] {
    min-width: 380px !important;
    width: 380px !important;
    background: var(--pure-white) !important;
    border-right: 1px solid var(--slate-200) !important;
    box-shadow: var(--shadow-md) !important;
}

[data-testid="stSidebar"] > div:first-child {
    padding: 2rem 1.5rem !important;
}

/* When collapsed, keep reasonable size */
[data-testid="stSidebar"][aria-expanded="false"] {
    min-width: 80px !important;
    width: 80px !important;
}

/* ========== MAIN CONTENT AREA ========== */
.main .block-container {
    max-width: 1000px !important;
    padding: 2rem 2rem 6rem 2rem !important;
    margin: 0 auto;
    background: white !important;
}

/* ========== TYPOGRAPHY ========== */
html, body, [class*="css"], .stMarkdown, .stText, p, div, span {
    font-family: 'Inter', system-ui, -apple-system, sans-serif !important;
    color: var(--slate-700) !important;
}

h1, h2, h3, .stMarkdown h1, .stMarkdown h2 {
    font-family: 'Inter', sans-serif !important;
    font-weight: 600 !important;
}

/* ========== BRAND HEADER (AU RAG Engine) ========== */
.brand-header {
    text-align: center;
    padding: 2rem 0 1.5rem 0;
    animation: fadeDown 0.5s ease;
}
.brand-title {
    font-size: 2.8rem;
    font-weight: 700;
    background: linear-gradient(135deg, var(--blue-600) 0%, var(--blue-400) 100%);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    background-clip: text;
    margin: 0 0 0.3rem 0;
    letter-spacing: -0.02em;
}
.brand-sub {
    font-size: 0.95rem;
    color: var(--slate-500) !important;
    font-weight: 400;
}
.brand-rule {
    width: 60px;
    height: 3px;
    background: linear-gradient(90deg, var(--blue-400), var(--blue-200));
    margin: 1rem auto 0;
    border-radius: 3px;
}

/* ========== CREATED BY AYESHA (Footer in sidebar) ========== */
.created-by {
    text-align: center;
    padding: 1.5rem 0 0.5rem 0;
    margin-top: 2rem;
    border-top: 1px solid var(--slate-200);
    font-size: 0.75rem;
    color: var(--slate-400) !important;
}
.created-by i {
    color: var(--blue-400);
    margin-right: 4px;
}
.created-by a {
    color: var(--blue-500);
    text-decoration: none;
    font-weight: 500;
}
.created-by a:hover {
    text-decoration: underline;
}

/* ========== FILE UPLOADER - WHITE BACKGROUND ========== */
[data-testid="stFileUploader"] {
    background: white !important;
    border: 2px dashed var(--blue-300) !important;
    border-radius: var(--radius) !important;
    padding: 1.5rem !important;
    transition: all 0.2s ease;
}
[data-testid="stFileUploader"]:hover {
    border-color: var(--blue-500) !important;
    background: white !important;
    box-shadow: 0 0 0 3px rgba(59, 106, 234, 0.1) !important;
}
[data-testid="stFileUploader"] > div,
[data-testid="stFileUploader"] > div > div,
[data-testid="stFileUploader"] > div > div > div {
    background: white !important;
}

/* Uploader button */
[data-testid="stFileUploader"] button {
    background: var(--blue-50) !important;
    color: var(--blue-600) !important;
    border: none !important;
}

/* ========== DOC STATS CARD ========== */
.doc-stats {
    background: white !important;
    border: 1px solid var(--blue-200);
    border-radius: var(--radius);
    padding: 1.25rem 1.5rem;
    margin: 1.25rem 0;
    box-shadow: var(--shadow-sm);
}
.doc-stats-title {
    font-size: 0.7rem;
    font-weight: 600;
    letter-spacing: 0.08em;
    text-transform: uppercase;
    color: var(--blue-600) !important;
    margin-bottom: 0.9rem;
}
.doc-stats-grid {
    display: grid;
    grid-template-columns: repeat(3, 1fr);
    gap: 0.75rem;
}
.stat-item {
    text-align: center;
    padding: 0.6rem 0.4rem;
    background: var(--blue-50);
    border-radius: var(--radius-sm);
    border: 1px solid var(--blue-100);
}
.stat-value {
    font-size: 1.4rem;
    font-weight: 700;
    color: var(--blue-600) !important;
    line-height: 1;
    display: block;
}
.stat-label {
    font-size: 0.68rem;
    color: var(--slate-500) !important;
    font-weight: 500;
    text-transform: uppercase;
    letter-spacing: 0.05em;
    display: block;
    margin-top: 0.2rem;
}

/* ========== CHAT MESSAGES ========== */
.stChatMessage {
    background: white !important;
    border-radius: var(--radius) !important;
    padding: 1rem !important;
    margin: 0.5rem 0 !important;
    box-shadow: var(--shadow-sm) !important;
    border: 1px solid var(--slate-100) !important;
}

/* User message slight blue tint */
[data-testid="stChatMessage"]:has([aria-label*="user"]) {
    background: linear-gradient(135deg, var(--blue-50), white) !important;
    border-left: 3px solid var(--blue-400) !important;
}

/* Assistant message */
[data-testid="stChatMessage"]:has([aria-label*="assistant"]) {
    background: white !important;
    border-left: 3px solid var(--slate-300) !important;
}

/* ========== CHAT INPUT - FIXED TEXT VISIBILITY ========== */
[data-testid="stChatInput"] {
    background: white !important;
    border: 2px solid var(--blue-200) !important;
    border-radius: 60px !important;
    box-shadow: var(--shadow-md) !important;
}

.st-emotion-cache-vj1c9o,
div[data-testid="stChatInput"] {
    background-color: white !important;
}

[data-testid="stChatInput"] textarea {
    background: white !important;
    color: var(--slate-800) !important;
    font-size: 0.95rem !important;
    font-weight: 400 !important;
}

[data-testid="stChatInput"] textarea:focus {
    color: var(--slate-800) !important;
    background: white !important;
}

[data-testid="stChatInput"] textarea::placeholder {
    color: var(--slate-400) !important;
    opacity: 0.8 !important;
}

[data-testid="stChatInput"]:focus-within {
    border-color: var(--blue-500) !important;
    box-shadow: 0 0 0 3px rgba(59, 106, 234, 0.15), var(--shadow-md) !important;
}

[data-testid="stChatInputSubmitButton"] button {
    background: var(--blue-500) !important;
    border-radius: 50% !important;
    transition: all 0.2s ease !important;
}

[data-testid="stChatInputSubmitButton"] button:hover {
    transform: scale(1.05) !important;
    background: var(--blue-600) !important;
}

/* Fix for any other text input issues */
.stChatInput textarea, 
.stChatInput input,
div[data-baseweb="input"] input,
div[data-baseweb="textarea"] textarea {
    color: var(--slate-800) !important;
    background: white !important;
}

/* ========== BUTTONS - WHITE BACKGROUND ========== */
.stButton > button,
.stDownloadButton > button,
button[kind="secondary"],
button[kind="primary"] {
    border-radius: 40px !important;
    border: 1px solid var(--blue-200) !important;
    background: white !important;
    color: var(--blue-600) !important;
    transition: all 0.2s ease !important;
}
.stButton > button:hover,
.stDownloadButton > button:hover {
    border-color: var(--blue-500) !important;
    background: var(--blue-50) !important;
    color: var(--blue-700) !important;
}

/* Force white background for all button containers */
div[data-testid="stButton"] button,
div[data-testid="stDownloadButton"] button {
    background: white !important;
}

/* ========== EXPORT BUTTON SPECIFIC FIX ========== */
.stDownloadButton button,
.stDownloadButton button[data-testid="baseButton-secondary"] {
    background-color: white !important;
    color: var(--blue-600) !important;
    border: 1px solid var(--blue-200) !important;
}

.stDownloadButton button:hover {
    background-color: var(--blue-50) !important;
}

/* ========== SUCCESS/INFO ALERTS ========== */
.stAlert[data-testid="stAlert"] {
    border-radius: var(--radius-sm) !important;
}
.stSuccess {
    background: linear-gradient(135deg, #ECFDF5, #D1FAE5) !important;
    border-left: 4px solid #10B981 !important;
    color: #065F46 !important;
}
.stInfo {
    background: var(--blue-50) !important;
    border-left: 4px solid var(--blue-500) !important;
}

/* ========== SIDEBAR SECTIONS ========== */
.sidebar-section {
    font-size: 0.7rem;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 0.08em;
    color: var(--blue-600) !important;
    margin: 1.5rem 0 0.6rem 0;
    padding-bottom: 0.4rem;
    border-bottom: 2px solid var(--blue-200);
}
.sidebar-brand {
    font-size: 1.6rem;
    font-weight: 700;
    background: linear-gradient(135deg, var(--blue-600), var(--blue-400));
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    margin-bottom: 0.2rem;
}
.sidebar-tagline {
    font-size: 0.78rem;
    color: var(--slate-500) !important;
    margin-bottom: 1.5rem;
}

/* ========== MODEL BADGE ========== */
.model-badge {
    display: inline-flex;
    align-items: center;
    gap: 0.3rem;
    background: var(--blue-50);
    border: 1px solid var(--blue-200);
    padding: 0.3rem 0.9rem;
    border-radius: 40px;
    font-size: 0.72rem;
    color: var(--blue-600);
    font-weight: 500;
}
.model-dot {
    width: 8px;
    height: 8px;
    background: #10B981;
    border-radius: 50%;
    display: inline-block;
    box-shadow: 0 0 0 2px #D1FAE5;
}

/* ========== CHIP / SUGGESTION BUTTONS ========== */
.chip-row {
    display: flex;
    flex-wrap: wrap;
    gap: 0.6rem;
    margin: 1rem 0;
}
.chip {
    background: white;
    border: 1px solid var(--blue-200);
    border-radius: 40px;
    padding: 0.4rem 1rem;
    font-size: 0.8rem;
    transition: all 0.2s;
}
.chip:hover {
    background: var(--blue-50);
    border-color: var(--blue-500);
}

/* ========== ANIMATIONS ========== */
@keyframes fadeDown {
    from { opacity: 0; transform: translateY(-15px); }
    to { opacity: 1; transform: translateY(0); }
}
@keyframes fadeUp {
    from { opacity: 0; transform: translateY(15px); }
    to { opacity: 1; transform: translateY(0); }
}

/* ========== EXPANDER ========== */
[data-testid="stExpander"] {
    background: var(--blue-50) !important;
    border: 1px solid var(--blue-200) !important;
    border-radius: var(--radius-sm) !important;
}

/* ========== REMOVE ANY BLACK BACKGROUNDS ========== */
div:not([data-testid="stSidebar"]) {
    background-color: transparent;
}

* {
    background-color: transparent;
}

.stApp, .stApp > div, .main, .block-container {
    background-color: white !important;
}
</style>
""", unsafe_allow_html=True)

# ── Session state init ──────────────────────────────────────────────────────
defaults = {
    "chat_history":        [],
    "current_file":        None,
    "vectorstore":         None,
    "conversation_chain":  None,
    "doc_stats":           {},
    "suggested_q_clicked": None,
    "show_sources":        False,
    "total_questions":     0,
}
for k, v in defaults.items():
    if k not in st.session_state:
        st.session_state[k] = v

# ── Sidebar ────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("""
    <div>
      <div class="sidebar-brand">🤖 AU RAG Engine</div>
      <div class="sidebar-tagline">Advanced RAG · LLaMA 3.3 70B</div>
    </div>
    """, unsafe_allow_html=True)

    # Model badge
    st.markdown("""
    <div class="model-badge">
      <span class="model-dot"></span>
      llama-3.3-70b · Active
    </div>
    """, unsafe_allow_html=True)

    st.markdown('<div class="sidebar-section">📂 Document</div>', unsafe_allow_html=True)
    uploaded_file = st.file_uploader(
        label="Upload PDF",
        type=["pdf"],
        label_visibility="collapsed"
    )

    # Doc stats in sidebar
    if st.session_state.doc_stats:
        ds = st.session_state.doc_stats
        st.markdown(f"""
        <div class="doc-stats">
          <div class="doc-stats-title">📄 {ds.get('name','Document')}</div>
          <div class="doc-stats-grid">
            <div class="stat-item">
              <span class="stat-value">{ds.get('pages', '—')}</span>
              <span class="stat-label">Pages</span>
            </div>
            <div class="stat-item">
              <span class="stat-value">{ds.get('chunks', '—')}</span>
              <span class="stat-label">Chunks</span>
            </div>
            <div class="stat-item">
              <span class="stat-value">{ds.get('words', '—')}</span>
              <span class="stat-label">~Words</span>
            </div>
          </div>
          <div style="font-size:0.7rem;color:var(--slate-500);margin-top:0.75rem;">
            ⏱ Loaded {ds.get('loaded_at','—')}
          </div>
        </div>
        """, unsafe_allow_html=True)

    # Settings
    st.markdown('<div class="sidebar-section">⚙️ Settings</div>', unsafe_allow_html=True)
    show_sources = st.toggle("📎 Show source chunks", value=st.session_state.show_sources)
    st.session_state.show_sources = show_sources

    # Actions
    if st.session_state.conversation_chain:
        st.markdown('<div class="sidebar-section">🛠 Actions</div>', unsafe_allow_html=True)

        col1, col2 = st.columns(2)
        with col1:
            if st.button("🧹 Clear chat", use_container_width=True):
                st.session_state.chat_history = []
                st.session_state.total_questions = 0
                if st.session_state.conversation_chain:
                    st.session_state.conversation_chain.memory.clear()
                st.rerun()

        # Export chat
        if st.session_state.chat_history:
            export_lines = [f"# AU RAG Engine Chat Export\n**Document:** {st.session_state.current_file}\n**Date:** {datetime.datetime.now().strftime('%Y-%m-%d %H:%M')}\n\n---\n"]
            for msg in st.session_state.chat_history:
                role = "**You**" if msg["role"] == "user" else "**AU RAG**"
                export_lines.append(f"{role}\n{msg['content']}\n")
            export_md = "\n".join(export_lines)
            with col2:
                st.download_button(
                    label="⬇ Export",
                    data=export_md,
                    file_name=f"au_rag_chat_{datetime.datetime.now().strftime('%Y%m%d_%H%M')}.md",
                    mime="text/markdown",
                    use_container_width=True
                )

    # About
    st.markdown('<div class="sidebar-section">ℹ️ About</div>', unsafe_allow_html=True)
    st.markdown("""
    <div style="font-size:0.78rem;color:var(--slate-500);line-height:1.6;">
    <b>AU RAG Engine</b> uses <b>FAISS</b> vector search + <b>HuggingFace embeddings</b>
    to retrieve relevant passages, then answers via <b>LLaMA 3.3 70B</b> on Groq.
    </div>
    """, unsafe_allow_html=True)

    # ── CREATED BY AYESHA ────────────────────────────────────────────────
    st.markdown("""
    <div class="created-by">
      <i class="fas fa-heart"></i> Created with <span style="color:var(--blue-500);">✨</span> by <strong>Ayesha</strong>
    </div>
    """, unsafe_allow_html=True)

# ── Main area ──────────────────────────────────────────────────────────────
# Header (AU RAG Engine branding)
st.markdown("""
<div class="brand-header">
  <div class="brand-title">🤖 AU RAG Engine</div>
  <div class="brand-sub">Advanced Retrieval-Augmented Generation · Chat with your PDFs</div>
  <div class="brand-rule"></div>
</div>
""", unsafe_allow_html=True)

# ── File processing (SAME FUNCTIONALITY - UNCHANGED) ────────────────────────
if uploaded_file:
    file_path = f"{working_dir}/{uploaded_file.name}"

    if st.session_state.current_file != uploaded_file.name:
        with open(file_path, "wb") as f:
            f.write(uploaded_file.getbuffer())

        st.session_state.chat_history = []
        st.session_state.total_questions = 0

        with st.spinner(f"🤖 Indexing {uploaded_file.name} with AU RAG Engine…"):
            documents = load_document(file_path)
            vectorstore = setup_vectorstore(documents)
            conversation_chain = create_chain(vectorstore)

            # Compute doc stats
            total_words = sum(len(d.page_content.split()) for d in documents)
            text_splitter_tmp = CharacterTextSplitter(separator="\n", chunk_size=1000, chunk_overlap=200)
            chunks_tmp = text_splitter_tmp.split_documents(documents)

            st.session_state.vectorstore = vectorstore
            st.session_state.conversation_chain = conversation_chain
            st.session_state.current_file = uploaded_file.name
            st.session_state.doc_stats = {
                "name": uploaded_file.name,
                "pages": len(documents),
                "chunks": len(chunks_tmp),
                "words": f"{total_words//1000}k" if total_words >= 1000 else str(total_words),
                "loaded_at": datetime.datetime.now().strftime("%H:%M"),
            }

        st.success(f"✅ **{uploaded_file.name}** successfully indexed! {len(documents)} pages ready for RAG.")
        st.rerun()

# ── Chat area (SAME FUNCTIONALITY - UNCHANGED) ──────────────────────────────
if st.session_state.conversation_chain:

    # Stats bar
    q_count = st.session_state.total_questions
    fname = st.session_state.current_file or "—"
    st.markdown(f"""
    <div style="display:flex; align-items:center; gap:0.75rem; margin-bottom:1rem; flex-wrap:wrap;">
      <div style="background:var(--blue-50); border-radius:40px; padding:0.3rem 1rem; font-size:0.8rem; color:var(--blue-600);">
        📄 {fname}
      </div>
      <div style="background:var(--slate-100); border-radius:40px; padding:0.3rem 1rem; font-size:0.8rem; color:var(--slate-600);">
        💬 {q_count} question{"s" if q_count != 1 else ""} asked
      </div>
    </div>
    """, unsafe_allow_html=True)

    # Suggested prompts (shown when chat is empty)
    if not st.session_state.chat_history:
        st.markdown("""
        <div style="margin-bottom:0.75rem;font-size:0.85rem;color:var(--slate-500);font-weight:500;">
          🤖 Suggested questions to ask your document:
        </div>
        """, unsafe_allow_html=True)
        suggestions = [
            "📋 Summarize this document",
            "🔑 What are the key points?",
            "❓ What questions does this answer?",
            "📌 What is the main conclusion?",
        ]
        cols = st.columns(len(suggestions))
        for i, (col, sug) in enumerate(zip(cols, suggestions)):
            with col:
                if st.button(sug, key=f"sug_{i}", use_container_width=True):
                    st.session_state.suggested_q_clicked = sug.split(" ", 1)[1]
                    st.rerun()

        st.markdown("<hr style='margin:1.5rem 0;'/>", unsafe_allow_html=True)

    # Display chat history
    for msg in st.session_state.chat_history:
        if msg["role"] == "user":
            with st.chat_message("user", avatar="👤"):
                st.markdown(msg["content"])
        else:
            with st.chat_message("assistant", avatar="🤖"):
                st.markdown(msg["content"])

    # Handle suggested question injection
    auto_question = None
    if st.session_state.suggested_q_clicked:
        auto_question = st.session_state.suggested_q_clicked
        st.session_state.suggested_q_clicked = None

    # Chat input
    user_input = st.chat_input("Ask anything about your document…") or auto_question

    if user_input:
        st.session_state.total_questions += 1
        st.session_state.chat_history.append({"role": "user", "content": user_input})

        with st.chat_message("user", avatar="👤"):
            st.markdown(user_input)

        with st.chat_message("assistant", avatar="🤖"):
            with st.spinner("🤖 AU RAG Engine is thinking..."):
                response = st.session_state.conversation_chain({"question": user_input})
                assistant_response = response["answer"]
                source_docs = response.get("source_documents", [])

            st.markdown(assistant_response)

            # Source chunks toggle
            if st.session_state.show_sources and source_docs:
                with st.expander(f"📎 View {len(source_docs)} source chunk(s) used"):
                    for i, doc in enumerate(source_docs):
                        page = doc.metadata.get("page", "?")
                        st.markdown(f"""
                        <div style="background:var(--blue-50);border:1px solid var(--blue-200);
                            border-radius:10px;padding:0.75rem;margin-bottom:0.5rem;
                            font-size:0.8rem;color:var(--slate-600);">
                          <span style="font-size:0.68rem;font-weight:600;color:var(--blue-600);">
                            📄 Chunk {i+1} · Page {page}
                          </span><br/>
                          {doc.page_content[:350]}…
                        </div>
                        """, unsafe_allow_html=True)

        st.session_state.chat_history.append({"role": "assistant", "content": assistant_response})
        st.rerun()

else:
    # Empty state
    if not uploaded_file:
        st.markdown("""
        <div style="text-align:center; padding:3rem 1rem;">
          <div style="font-size:4rem; margin-bottom:1rem;">🤖</div>
          <div style="font-size:1.8rem; font-weight:600; background:linear-gradient(135deg, #3B6AEA, #5B82F5); -webkit-background-clip:text; -webkit-text-fill-color:transparent; margin-bottom:0.75rem;">
            AU RAG Engine
          </div>
          <div style="font-size:0.95rem; color:var(--slate-500); max-width:420px; margin:0 auto; line-height:1.6;">
            Upload a PDF in the sidebar and start asking questions.<br>
            Get intelligent answers powered by advanced RAG + LLaMA 3.3.
          </div>
        </div>
        """, unsafe_allow_html=True)
    else:
        st.info("🤖 Indexing your document… please wait a moment.")