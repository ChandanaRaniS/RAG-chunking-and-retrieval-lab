# RAG Chunking & Retrieval Lab

This app demonstrates a retrieval-augmented generation pipeline:

1. **Load** a TXT, Markdown, or text-based PDF document.
2. **Chunk** it with 12 chunking strategies.
3. **Embed** chunks with sentence-transformers and normalize the vectors.
4. **Store** the vectors in Streamlit's in-process cache for reuse during the app session.
5. **Retrieve** the top-K chunks by cosine similarity and evaluate retrieval.
6. **Generate** an answer from the retrieved context with Ollama or Claude, or use retrieval-only mode.

## Run on Windows

From the folder containing `app.py`:

```powershell
py -m venv .venv
.venv\Scripts\activate
python -m pip install -r requirements.txt
streamlit run app.py
```

The first run downloads the selected embedding model.

## Answer generation

- **Ollama:** Install and start Ollama, then download a model with `ollama pull llama3.2`. The app calls the local Ollama API at `http://localhost:11434`.
- **Claude API:** Set `ANTHROPIC_API_KEY` in the environment before launching Streamlit. In PowerShell, use `$env:ANTHROPIC_API_KEY="your-api-key"`. Alternatively, add the key to `.streamlit\secrets.toml` as `ANTHROPIC_API_KEY = "your-api-key"`.

The API key is read from the environment or Streamlit secrets; do not put it in `app.py`.

You can also refer to the prompt guide document which contains the prompts that were helpful for this particular project

---

## Contributors

- [Arun R K](https://github.com/arunkadli)
- [Chandana Rani S](https://github.com/ChandanaRaniS)

