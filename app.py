import streamlit as st
from src.rag_pipeline import LocalRAGPipeline
from src.classifier import classify_customer_persona
from src.escalator import assess_escalation_triggers, generate_handoff_summary
from src.generator import generate_persona_response

st.set_page_config(page_title="Persona Support Agent", layout="wide")
st.title("🤖 Adaptive Customer Support Platform")
st.caption("Fusing RAG, Persona Classification, and Automated Human Escalations")

# Persistent State Initializations
if "rag" not in st.session_state:
    with st.spinner("Indexing support knowledge base files into ChromaDB..."):
        pipeline = LocalRAGPipeline()
        pipeline.build_knowledge_base()
        st.session_state["rag"] = pipeline

rag = st.session_state["rag"]

user_query = st.text_input("Enter customer support communication request:")

if user_query:
    # Pipeline Orchestration Execution
    with st.spinner("Processing pipeline tracks..."):
        classification = classify_customer_persona(user_query)
        detected_persona = classification["persona"]
        
        # Retrieval Phase
        context_chunks = rag.retrieve_context(user_query)
        
        # Escalation Checks
        should_escalate = assess_escalation_triggers(user_query, context_chunks)
        
        # Display Outputs Layout
        col1, col2 = st.columns(2)
        
        with col1:
            st.subheader("📋 System Analytics Metadata")
            st.metric(label="Detected Archetype", value=detected_persona)
            st.write(f"**Classification Justification:** {classification['reasoning']}")
            
            st.write("### 🗂️ Grounded Context Chunks Found")
            for chunk in context_chunks:
                # Use .get() with fallback defaults to prevent KeyError tracebacks
                source_name = chunk.get("source", "Unknown Document")
                match_score = chunk.get("score", 0.0)
                chunk_text = chunk.get("text", "")
                
                st.info(f"**Source:** {source_name} (Match Confidence: {match_score})\n\n{chunk_text}")
                
        with col2:
            st.subheader("💬 Generated Interactive Layer Output")
            if should_escalate:
                st.error("🚨 Escalation Criteria Triggered")
                st.warning("Issue requires manual intervention. Handoff context compiled.")
                
                handoff_json = generate_handoff_summary(user_query, detected_persona, context_chunks)
                st.code(handoff_json, language="json")
            else:
                st.success("✅ Handled Successfully by Agent")
                response_text = generate_persona_response(user_query, detected_persona, context_chunks)
                st.write(response_text)