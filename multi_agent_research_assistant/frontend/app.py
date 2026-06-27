import streamlit as st
import httpx
import os
import json

# Set Page Config
st.set_page_config(
    page_title="Multi-Agent Research Assistant",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom Sleek CSS for Dark-Glassmorphism UI
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Outfit:wght@300;400;600;800&family=Space+Grotesk:wght@400;700&display=swap');
    
    html, body, [class*="css"] {
        font-family: 'Outfit', sans-serif;
    }
    
    /* Sleek gradient background */
    .stApp {
        background: linear-gradient(135deg, #0f111a 0%, #151828 50%, #0d0e15 100%);
        color: #e2e8f0;
    }
    
    /* Glassmorphism containers */
    div.stButton > button {
        background: linear-gradient(135deg, #4f46e5 0%, #3b82f6 100%);
        color: white;
        border: none;
        padding: 0.6rem 1.4rem;
        border-radius: 12px;
        font-weight: 600;
        letter-spacing: 0.5px;
        transition: all 0.3s cubic-bezier(0.4, 0, 0.2, 1);
        box-shadow: 0 4px 15px rgba(59, 130, 246, 0.2);
    }
    div.stButton > button:hover {
        transform: translateY(-2px);
        box-shadow: 0 6px 20px rgba(59, 130, 246, 0.4);
        background: linear-gradient(135deg, #3b82f6 0%, #2563eb 100%);
        color: white;
    }
    
    /* Styled agent nodes */
    .agent-pill {
        display: inline-block;
        background: rgba(255, 255, 255, 0.05);
        border: 1px solid rgba(255, 255, 255, 0.1);
        padding: 0.4rem 0.8rem;
        border-radius: 20px;
        margin: 5px;
        font-size: 0.85rem;
        color: #a5b4fc;
        backdrop-filter: blur(10px);
    }
    .agent-pill-active {
        background: rgba(79, 70, 229, 0.2);
        border: 1px solid #6366f1;
        color: #c7d2fe;
    }
</style>
""", unsafe_allow_html=True)

# API Endpoint Configuration
API_URL = os.environ.get("BACKEND_API_URL", "http://localhost:8000")

# Sidebar - Setup & Fine-Tuning
with st.sidebar:
    st.image("https://img.icons8.com/?size=100&id=114322&format=png", width=80)
    st.markdown("# System Panel")
    
    st.markdown("---")
    
    # Document Upload Area
    st.markdown("### 📂 Upload Knowledge Base")
    uploaded_files = st.file_uploader("Upload documents (PDF, DOCX, TXT, MD)", accept_multiple_files=True)
    if uploaded_files:
        for uploaded_file in uploaded_files:
            if st.button(f"Index {uploaded_file.name}"):
                with st.spinner(f"Ingesting & Embedding {uploaded_file.name}..."):
                    try:
                        files = {"file": (uploaded_file.name, uploaded_file.getvalue(), uploaded_file.type)}
                        data = {"user_id": "default_user"}
                        r = httpx.post(f"{API_URL}/upload", files=files, data=data, timeout=30.0)
                        if r.status_code == 200:
                            st.success(f"Successfully indexed {uploaded_file.name}!")
                        else:
                            st.error("Failed to upload document.")
                    except Exception as e:
                        st.error(f"Error connecting to backend: {e}")
                        
    st.markdown("---")
    
    # Fine-Tuning Control Center
    st.markdown("### ⚙️ Fine-Tuning Controls")
    if st.button("🚀 Trigger QLoRA Training"):
        with st.spinner("Executing SFT Training Pipeline (Simulated)..."):
            try:
                r = httpx.post(f"{API_URL}/train", timeout=60.0)
                if r.status_code == 200:
                    res = r.json()
                    st.success("Fine-Tuning execution finished!")
                    st.json(res)
                else:
                    st.error("Failed to run training.")
            except Exception as e:
                st.error(f"Error triggering fine-tune: {e}")

# Header
st.title("🤖 Multi-Agent Research Assistant")
st.markdown("*Production-Grade Collaborating Agent Swarms for RAG, Search, and Analysis*")

# State Management for Chat History
if "messages" not in st.session_state:
    st.session_state.messages = []
if "last_activity" not in st.session_state:
    st.session_state.last_activity = []
if "last_eval" not in st.session_state:
    st.session_state.last_eval = {}
if "last_citations" not in st.session_state:
    st.session_state.last_citations = []

# Main Layout
col_chat, col_details = st.columns([3, 2])

with col_chat:
    st.markdown("### 💬 Agent Conversation")
    
    # Display Chat History
    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            
    # Chat Input
    query = st.chat_input("Enter your research query...")
    if query:
        # Append User Input
        st.session_state.messages.append({"role": "user", "content": query})
        with st.chat_message("user"):
            st.markdown(query)
            
        with st.chat_message("assistant"):
            with st.spinner("Supervisor orchestrating agent swarm..."):
                try:
                    payload = {"query": query, "user_id": "default_user", "session_id": "default_session"}
                    r = httpx.post(f"{API_URL}/chat", json=payload, timeout=45.0)
                    if r.status_code == 200:
                        res = r.json()
                        ans = res["answer"]
                        st.markdown(ans)
                        
                        # Store State Values
                        st.session_state.messages.append({"role": "assistant", "content": ans})
                        st.session_state.last_activity = res.get("agent_activity", [])
                        st.session_state.last_eval = res.get("eval_report", {})
                        st.session_state.last_citations = res.get("citations", [])
                        
                        # Rerun to update details panel
                        st.rerun()
                    else:
                        st.error("Error processing request by backend agent swarm.")
                except Exception as e:
                    st.error(f"Failed to communicate with agent backend: {e}")

# Sidebar details / Dashboard Panel
with col_details:
    st.markdown("### 📊 Agent Swarm Activity & Metrics")
    
    # Tabs for different visualizations
    tab_activity, tab_sources, tab_eval = st.tabs(["🕵️ Activity", "📚 Sources", "📈 Evaluation"])
    
    with tab_activity:
        if st.session_state.last_activity:
            st.markdown("#### Execution Trace Flow")
            for idx, act in enumerate(st.session_state.last_activity):
                st.markdown(f"""
                <div style="background: rgba(255,255,255,0.03); padding: 0.8rem; border-radius: 8px; margin-bottom: 8px; border-left: 3px solid #4f46e5;">
                    <strong>Step {idx+1}: {act['agent']}</strong><br/>
                    <small style='color: #a5b4fc;'>Action: {act['action']}</small><br/>
                    <small style='color: #94a3b8;'>Details: {act['details']}</small>
                </div>
                """, unsafe_allow_html=True)
        else:
            st.info("No active agent traces recorded yet. Query the assistant to view execution steps.")
            
    with tab_sources:
        if st.session_state.last_citations:
            st.markdown("#### Attached Grounded Sources")
            for cit in st.session_state.last_citations:
                st.markdown(f"- `{cit}`")
        else:
            st.info("No citation anchors retrieved.")
            
    with tab_eval:
        if st.session_state.last_eval:
            st.markdown("#### Swarm Quality Metrics (RAGAS & DeepEval)")
            
            metrics = st.session_state.last_eval.get("metrics", {})
            ragas_m = metrics.get("ragas", {})
            deepeval_m = metrics.get("deepeval", {})
            
            col_m1, col_m2 = st.columns(2)
            with col_m1:
                st.metric("Faithfulness (RAGAS)", f"{ragas_m.get('faithfulness', 0.0)*100:.0f}%")
                st.metric("Answer Relevancy", f"{ragas_m.get('answer_relevancy', 0.0)*100:.0f}%")
            with col_m2:
                st.metric("Hallucination Score", f"{deepeval_m.get('hallucination_score', 0.0)}")
                st.metric("Correctness Score", f"{deepeval_m.get('correctness_score', 0.0)}")
                
            status = st.session_state.last_eval.get("status", "PASS")
            if status == "PASS":
                st.success("Factual Consistency Check: PASS")
            else:
                st.warning("Factual Consistency Check: WARNING (Possible grounding gaps)")
        else:
            st.info("No evaluation reports generated yet.")
