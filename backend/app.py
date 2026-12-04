import os
from pathlib import Path

from flask import Flask, jsonify, request
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_openai import ChatOpenAI
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pypdf import PdfReader


ROOT = Path(__file__).resolve().parents[1]
POLICY_DIR = ROOT / "Dataset" / "Data"
EMBED_MODEL = "HarishMaths/Hotel-Policy-Embedding"
MAX_K = 8


def build_vectorstore():
    documents = []
    for pdf_path in sorted(POLICY_DIR.glob("*.pdf")):
        reader = PdfReader(str(pdf_path))
        for page_number, page in enumerate(reader.pages, start=1):
            text = page.extract_text() or ""
            if text.strip():
                documents.append(
                    Document(
                        page_content=text,
                        metadata={
                            "source": pdf_path.name,
                            "page": page_number,
                        },
                    )
                )

    if not documents:
        raise RuntimeError(f"No readable policy PDF pages found in {POLICY_DIR}")

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1200,
        chunk_overlap=180,
    )
    chunks = splitter.split_documents(documents)
    if not chunks:
        raise RuntimeError("The policy PDFs produced no searchable text chunks.")

    embeddings = HuggingFaceEmbeddings(
        model_name=EMBED_MODEL,
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True},
    )
    return FAISS.from_documents(chunks, embeddings)


app = Flask("AuroraStay RAG API")
vectorstore = build_vectorstore()
print(f"Loaded {vectorstore.index.ntotal} policy chunks.", flush=True)


def parse_request():
    data = request.get_json(silent=True)
    if not isinstance(data, dict):
        return None, (jsonify({"error": "A JSON request body is required."}), 400)

    query = data.get("query")
    if not isinstance(query, str) or not query.strip():
        return None, (jsonify({"error": "A non-empty query is required."}), 400)

    try:
        k = int(data.get("k", 3))
    except (TypeError, ValueError):
        return None, (jsonify({"error": "k must be an integer from 1 to 8."}), 400)
    if not 1 <= k <= MAX_K:
        return None, (jsonify({"error": "k must be an integer from 1 to 8."}), 400)

    return {"query": query.strip(), "k": k, **data}, None


def retrieve(query, k):
    results = vectorstore.similarity_search(query, k=k)
    return [
        {
            "content": doc.page_content,
            "source": doc.metadata.get("source", "Unknown"),
            "page": doc.metadata.get("page"),
        }
        for doc in results
    ]


def generate_answer(query, chunks, data):
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        return None, (
            jsonify(
                {
                    "error": (
                        "The OPENAI_API_KEY Codespaces secret is not configured. "
                        "Add it in GitHub Settings > Secrets and variables > Codespaces, "
                        "then restart the Codespace."
                    )
                }
            ),
            503,
        )

    try:
        temperature = float(data.get("temperature", 0.0))
        top_p = float(data.get("top_p", 1.0))
        max_tokens = int(data.get("max_tokens", 512))
    except (TypeError, ValueError):
        return None, (jsonify({"error": "Invalid model parameters."}), 400)

    if not 0 <= temperature <= 1 or not 0 < top_p <= 1 or not 64 <= max_tokens <= 2048:
        return None, (jsonify({"error": "Model parameters are outside allowed limits."}), 400)

    base_url = os.getenv("OPENAI_API_BASE", "").strip() or None
    model = ChatOpenAI(
        model=data.get("model_name", "gpt-4o-mini"),
        temperature=temperature,
        top_p=top_p,
        max_tokens=max_tokens,
        api_key=api_key,
        base_url=base_url,
    )
    context = "\n\n".join(
        f"Source: {chunk['source']}, page {chunk['page']}\n{chunk['content']}"
        for chunk in chunks
    )
    prompt = (
        "You are an AuroraStay hotel-policy assistant. Answer using only the "
        "provided policy context. Include material conditions, fees, and "
        "exceptions. Do not guess or use outside knowledge. If the context "
        "does not answer the question, say so plainly.\n\n"
        f"Question:\n{query}\n\nPolicy context:\n{context}"
    )
    return model.invoke(prompt).content, None


@app.get("/")
def home():
    return "AuroraStay RAG API is running."


@app.get("/health")
def health():
    return jsonify({"status": "ok", "policy_chunks": vectorstore.index.ntotal})


@app.post("/v1/relevant_chunks")
def relevant_chunks():
    data, error = parse_request()
    if error:
        return error
    chunks = retrieve(data["query"], data["k"])
    return jsonify({"query": data["query"], "k": data["k"], "relevant_chunks": chunks})


@app.post("/v1/answer")
@app.post("/v1/answer_with_relevant_chunks")
def answer():
    data, error = parse_request()
    if error:
        return error

    chunks = retrieve(data["query"], data["k"])
    answer_text, error = generate_answer(data["query"], chunks, data)
    if error:
        return error

    result = {"query": data["query"], "k": data["k"], "answer": answer_text}
    if request.path.endswith("answer_with_relevant_chunks"):
        result["relevant_chunks"] = chunks
    return jsonify(result)


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=7860)
