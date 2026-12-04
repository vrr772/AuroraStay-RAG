# AuroraStay RAG Assistant

An end-to-end retrieval-augmented-generation notebook for answering hotel policy questions from the AuroraStay policy documents.

## Dataset

Policy PDFs and benchmark CSV files are in `Dataset/Data/`.

## Setup

1. Install dependencies from the notebook's setup cell.
2. Copy `config.template.json` to `config.json`.
3. Add your OpenAI-compatible API key and base URL to `config.json`.
4. Open `Full_Code_Notebook.ipynb` and run all cells.

`config.json` is intentionally excluded by `.gitignore`; never commit API credentials.

## Evaluation

The notebook uses `Dataset/Data/evaluation.csv` and `Dataset/Data/test.csv` with retrieval, faithfulness, precision, recall, and relevancy metrics.

## Deployment

The repository includes a GitHub Codespaces configuration. Add the following
repository Codespaces secrets before creating a Codespace:

- `OPENAI_API_KEY` (required for generated answers)
- `OPENAI_API_BASE` (optional; omit it to use the standard OpenAI API)

Open the repository and choose **Code → Codespaces → Create codespace on main**.
The Codespace installs the dependencies, builds a FAISS index from the policy
PDFs, and starts the API and Streamlit frontend. Forwarded ports 7860 and 8501
are configured as public; share the port 8501 URL with reviewers.

The first startup downloads the embedding model and may take several minutes.
The API health check is at `/health`. For local development, run
`bash scripts/setup.sh`, then `bash scripts/start_services.sh`.

The `backend_files/` and `frontend_files/` export cells in the notebook remain
available for the original Docker-based deployment workflow.
