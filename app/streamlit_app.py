import os
import httpx
import streamlit as st

API_URL = os.getenv("API_URL", "http://localhost:8000")

st.set_page_config(
    page_title="Enterprise Knowledge Portal",
    layout="wide",
)

st.title("Knowledge Retrieval System")
st.markdown("Retrieval-Augmented Generation (RAG) with Role-Based Access Control")
st.divider()

with st.sidebar:
    st.subheader("System Settings")
    clearance = st.selectbox(
        "Access Clearance Level",
        options=["Public", "Internal", "Confidential"],
        index=0,
        help="Filters the document index based on your current authorization."
    )
    st.markdown("---")
    st.markdown("**Clearance Definitions:**")
    st.markdown("- **Public:** General company information")
    st.markdown("- **Internal:** Engineering wikis and internal documentation")
    st.markdown("- **Confidential:** Financial reports and sensitive data")
    st.markdown("---")
    with st.expander("System Maintenance"):
        st.caption("Execute after adding new documents to the data directory.")
        if st.button("Run Document Ingestion", use_container_width=True):
            with st.spinner("Indexing documents..."):
                try:
                    response = httpx.post(f"{API_URL}/ingest", timeout=300.0)
                    response.raise_for_status()
                    data = response.json()
                    st.success(
                        f"Index updated: {data['chunks_indexed']} chunks "
                        f"processed from {data['documents_loaded']} documents."
                    )
                except httpx.ConnectError:
                    st.error("Connection failed. Verify the API backend is running.")

st.subheader("Query Interface")
question = st.text_input(
    "Enter your search query:",
    placeholder="e.g., What are the standard office hours?",
    label_visibility="collapsed"
)

if st.button("Submit Query", type="primary", disabled=not question):
    with st.spinner("Retrieving sources and generating response..."):
        try:
            response = httpx.post(
                f"{API_URL}/ask",
                json={"question": question, "clearance": clearance.lower()},
                timeout=120.0,
            )
            response.raise_for_status()
            data = response.json()

            st.markdown("### Generated Response")
            st.info(data["answer"])

            with st.container():
                st.markdown("### Retrieval Metrics")
                col1, col2, col3 = st.columns(3)
                with col1:
                    st.metric("Confidence Score", f"{data['confidence_score']:.1%}")
                with col2:
                    st.metric("Citations Found", str(data["citations"]))
                with col3:
                    st.metric("Clearance Applied", str(data["clearance_used"]).capitalize())

        except httpx.HTTPStatusError as e:
            error_msg = e.response.json().get('detail', str(e))
            st.error(f"API Error ({e.response.status_code}): {error_msg}")
        except httpx.ConnectError:
            st.error(
                "Cannot connect to the backend services. "
                "Ensure the FastAPI server is running via: "
                "`uvicorn app.main:app --host 0.0.0.0 --port 8000`"
            )