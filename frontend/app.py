import os

import requests
import streamlit as st


BACKEND_URL = os.getenv("AURORASTAY_API_URL", "http://localhost:7860").rstrip("/")

st.set_page_config(page_title="AuroraStay Policy Assistant", page_icon="🏨")
st.title("AuroraStay Policy Assistant")
st.caption("Answers are grounded in the AuroraStay policy documents.")

with st.sidebar:
    st.header("Response settings")
    include_sources = st.toggle("Show supporting policy excerpts", value=True)
    k = st.slider("Policy excerpts to retrieve", min_value=1, max_value=8, value=3)

question = st.text_input(
    "Ask a hotel-policy question",
    placeholder="What is the cancellation deadline for a flexible reservation?",
)

if st.button("Get answer", type="primary"):
    if not question.strip():
        st.warning("Enter a question first.")
    else:
        endpoint = (
            "/v1/answer_with_relevant_chunks"
            if include_sources
            else "/v1/answer"
        )
        try:
            with st.spinner("Searching policy documents and preparing an answer..."):
                response = requests.post(
                    f"{BACKEND_URL}{endpoint}",
                    json={"query": question, "k": k},
                    timeout=180,
                )
            if not response.ok:
                details = response.json().get("error", response.text)
                st.error(f"Request failed ({response.status_code}): {details}")
            else:
                result = response.json()
                st.subheader("Answer")
                st.write(result["answer"])
                for index, chunk in enumerate(result.get("relevant_chunks", []), start=1):
                    with st.expander(
                        f"Source {index}: {chunk['source']} (page {chunk['page']})"
                    ):
                        st.write(chunk["content"])
        except requests.RequestException as exc:
            st.error(f"Could not reach the API at {BACKEND_URL}: {exc}")
