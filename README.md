# Local RAG starter

A small Python command-line RAG pipeline that runs inference directly in Python. It reads PDF, TXT, and Markdown files, creates embeddings with a local Sentence Transformers model, stores chunks and vectors in a local SQLite database, retrieves the nearest chunks with cosine similarity, and asks a local GGUF chat model to answer with source labels. It does not use Ollama or a hosted inference API.

## Beginner setup (Windows)

You need to do the setup once while connected to the internet. After the Python packages and two models are downloaded, the RAG program can run offline.

### 1. Open PowerShell in this project folder

In File Explorer, open the project folder, click the address bar, type `powershell`, and press Enter. You should now have a PowerShell window whose current folder contains `rag.py` and `requirements.txt`.

### 2. Make a private Python environment and install the packages

Copy these commands into that PowerShell window, one at a time:

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

The first command creates a small isolated Python setup for this project. The second turns it on. You should see `(.venv)` at the left of the PowerShell prompt. The last commands install the code libraries. If PowerShell says scripts are disabled when activating, run `Set-ExecutionPolicy -Scope Process Bypass`, then try the activation command again in the same window.

### 3. Download the two model files

These are downloaded from Hugging Face. The first model turns text into searchable number lists; the second writes answers. The second download is about 2.5 GB. It is a one-time download.

```powershell
hf download sentence-transformers/all-MiniLM-L6-v2 --local-dir models/embedding
hf download Qwen/Qwen3-4B-GGUF Qwen3-4B-Q4_K_M.gguf --local-dir models/chat
```

If PowerShell says `hf` is not recognized, install the downloader in the active environment and retry both commands:

```powershell
python -m pip install huggingface_hub
```

The model files should end up here:

- `models/embedding/` (a folder containing several files)
- `models/chat/Qwen3-4B-Q4_K_M.gguf` (one large file)

### 4. Point the program at the chat model

Run this in the same PowerShell window. It tells the program where the large model file is:

```powershell
$env:RAG_LLM_MODEL_PATH = (Resolve-Path ".\models\chat\Qwen3-4B-Q4_K_M.gguf").Path
```

### 5. Start the browser app

In PowerShell, run:

```powershell
streamlit run app.py
```

Streamlit should open the app in your browser. If it prints a local address instead, hold Ctrl and click that address. Leave this PowerShell window open while using the app. The app has a file picker, an **Index documents** button, and a question box.

Click **Index documents** once before asking anything. It indexes the example document. To use your own files, upload PDF, `.txt`, or `.md` files in the left sidebar, click **Save uploaded files**, then click **Index documents** again. Enter a question and click **Get answer**. The app shows the answer and the passages it found underneath.

### 6. Optional: check retrieval quality

The evaluation file contains two starter questions. In a second PowerShell window opened in the same project folder, run:

```powershell
.\.venv\Scripts\python.exe evaluate.py
```

It reports how often the expected source file appeared in the top five search results. This checks document retrieval only; it does not prove the answer text is correct. Add more question/source pairs to `evaluation/questions.jsonl` to make the check more useful for your documents.

### Command-line option

You can also try it without the browser page:

```powershell
python rag.py ingest documents
python rag.py query "What does RAG do?"
```

### What each command does

`ingest` reads files, cuts them into smaller pieces, and saves searchable versions in `.rag/index.sqlite3`. `query` finds the most relevant pieces, sends them to the local chat model, and prints an answer with source names. `streamlit run app.py` starts the browser page. You do not start Ollama or a separate model server.

## Requirements and notes

- Python 3.10 or newer
- Internet only for the initial package and model downloads
- A few GB of free disk space and RAM for the 4B chat model; answers may be slow on a CPU-only computer
- The GGUF chat model is Apache 2.0 licensed; check the embedding model's license on its model page too

If package installation fails around `llama-cpp-python`, copy the complete error text; on some Windows computers it needs a compatible wheel or C++ build tools. This starter handles text-based PDFs; scanned PDFs need OCR before ingestion.

The index is stored at `.rag/index.sqlite3`. Re-ingesting a source replaces that source's chunks in the index. PDF page numbers are retained for citations. This starter handles text-based PDFs; scanned PDFs need OCR before ingestion. Inference defaults to CPU and can be slow with larger models.

## Configuration

Set environment variables before running the commands if your local model paths or context size differ:

```powershell
$env:RAG_EMBED_MODEL_PATH = "C:\models\my-embedding-model"
$env:RAG_LLM_MODEL_PATH = "C:\models\my-chat-model.gguf"
$env:RAG_CONTEXT_SIZE = "4096"
```

This is a compact prototype: it scores every chunk in SQLite for each question, which is fine for small collections. For larger collections, replace the linear search with a vector index and add metadata filters, OCR, and evaluation against representative questions.
