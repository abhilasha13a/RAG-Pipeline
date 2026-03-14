import streamlit as st
import os
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.llms import Ollama

# --- PAGE CONFIGURATION ---
st.set_page_config(page_title="PM Prep | Abhilasha", page_icon="🚀", layout="centered")

# --- CUSTOM CSS FOR BEAUTIFUL UI ---
st.markdown("""
<style>
    .main-title { font-size: 2.5rem; font-weight: 700; color: #1E3A8A; text-align: center; margin-bottom: 0px;}
    .sub-title { font-size: 1.2rem; color: #6B7280; text-align: center; margin-bottom: 30px;}
</style>
""", unsafe_allow_html=True)

st.markdown('<div class="main-title">🚀 PM Prep</div>', unsafe_allow_html=True)
st.markdown('<div class="sub-title">Created by Abhilasha</div>', unsafe_allow_html=True)

# --- CACHED HEAVY LIFTING & FAISS SAVING ---
@st.cache_resource(show_spinner="Loading casebook into memory, may take a few moments......")
def load_and_process_documents():
    embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
    
    # 1. Check if the database is already saved to your hard drive
    if os.path.exists("faiss_index"):
        # Load from disk (INSTANT)
        db = FAISS.load_local("faiss_index", embeddings, allow_dangerous_deserialization=True)
        return db

    # 2. If not, build it from the PDF (This is only slow the very first time)
    documents = []
    if os.path.exists("documents"):
        for file in os.listdir("documents"):
            if file.lower().endswith(".pdf"):
                loader = PyPDFLoader(f"documents/{file}")
                documents.extend(loader.load())
    
    if not documents:
        return None
        
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=800, chunk_overlap=150)
    docs = text_splitter.split_documents(documents)
    
    db = FAISS.from_documents(docs, embeddings)
    
    # 3. Save it so it loads instantly next time
    db.save_local("faiss_index")
    
    return db

db = load_and_process_documents()

if db is None:
    st.error("🚨 CRITICAL: No text loaded. Please ensure your PDF is inside the 'documents' folder.")
    st.stop()

# --- INITIALIZE LOCAL LLM ---
# Swapped to the ultra-fast 1 billion parameter Gemma 3 model
llm = Ollama(model="gemma3:1b")

# --- UI LAYOUT: TABS ---
tab1, tab2 = st.tabs(["📚 Casebook Chat", "🎯 Interactive Practice"])

# --- TAB 1: CHAT INTERFACE ---
with tab1:
    st.markdown("### Ask anything about the concepts or cases")
    
    if "messages" not in st.session_state:
        st.session_state.messages = []

    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])

    if prompt := st.chat_input("E.g., What is the framework for a GTM strategy?"):
        st.chat_message("user").markdown(prompt)
        st.session_state.messages.append({"role": "user", "content": prompt})

        with st.spinner("Searching the casebook..."):
            results = db.similarity_search(prompt, k=3)
            context = "\n".join([doc.page_content for doc in results])
            
            ai_prompt = f"Use the context below from the PM casebook to answer the question. \n\nContext:\n{context}\n\nQuestion:\n{prompt}"
            response = llm.invoke(ai_prompt)
            
        with st.chat_message("assistant"):
            st.markdown(response)
        st.session_state.messages.append({"role": "assistant", "content": response})

# --- TAB 2: INTERACTIVE PRACTICE ---
with tab2:
    st.markdown("### Generate Practice Scenarios")
    st.write("Select a topic to generate a question based on the casebook. Then use the toggles to see hints and the suggested answer.")
    
    topic = st.selectbox("Select a PM Topic:", ["Product Design", "Root Cause Analysis (RCA)", "Go-To-Market (GTM)", "Product Strategy", "Metrics & Pricing"])
    
    if st.button("Generate Case Question"):
        with st.spinner("Generating question from the casebook..."):
            topic_results = db.similarity_search(f"Give me an example of a {topic} case study question", k=2)
            topic_context = "\n".join([doc.page_content for doc in topic_results])
            
            q_prompt = f"Based on this context about {topic}: {topic_context}. Generate a short, challenging PM interview question. Just the question, nothing else."
            st.session_state.current_question = llm.invoke(q_prompt)
            
            hint_prompt = f"Give a 2-bullet point framework or hint to solve this question: {st.session_state.current_question}"
            st.session_state.current_hint = llm.invoke(hint_prompt)
            
            ans_prompt = f"Based on this context: {topic_context}. Give a concise, well-structured answer to this PM question: {st.session_state.current_question}"
            st.session_state.current_answer = llm.invoke(ans_prompt)

    if "current_question" in st.session_state:
        st.info(f"**Question:** {st.session_state.current_question}")
        
        with st.expander("💡 Click for a Hint / Framework"):
            st.write(st.session_state.current_hint)
            
        with st.expander("✅ Click to see the Suggested Answer"):
            st.write(st.session_state.current_answer)