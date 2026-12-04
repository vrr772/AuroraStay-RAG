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

The notebook exports a Flask backend and Streamlit frontend under `backend_files/` and `frontend_files/`. Set `AURORASTAY_API_URL` to the deployed backend URL when testing the API.
