import os
import re
import numpy as np
import pandas as pd
import requests
import streamlit as st
from streamlit.errors import StreamlitSecretNotFoundError

st.set_page_config(page_title="RAG Chunking & Retrieval Lab", layout="wide")

# ---------------------------------------------------------------- config
MODELS = {
    1: "sentence-transformers/all-MiniLM-L6-v2",
    2: "sentence-transformers/all-mpnet-base-v2",
    3: "BAAI/bge-small-en-v1.5",
    4: "BAAI/bge-base-en-v1.5",
}
BGE_PREFIX = "Represent this sentence for searching relevant passages: "


@st.cache_resource(show_spinner="Loading embedding model...")
def get_model(name):
    from sentence_transformers import SentenceTransformer
    return SentenceTransformer(name)


@st.cache_data(show_spinner=False)
def embed(name, texts):
    return get_model(name).encode(list(texts), normalize_embeddings=True, batch_size=32)


def embed_query(name, q):
    if "bge" in name:
        q = BGE_PREFIX + q
    return get_model(name).encode([q], normalize_embeddings=True)[0]


# ---------------------------------------------------------------- helpers
def sentences(text):
    return [s.strip() for s in re.split(r"(?<=[.!?])\s+|\n{2,}", text.strip()) if s.strip()]


def group(items, n, sep=" "):
    return [sep.join(items[i:i + n]) for i in range(0, len(items), n)]


def split_headings(text, pattern):
    chunks, cur, found = [], [], 0
    for line in text.splitlines():
        if re.match(pattern, line.strip()) and cur:
            chunks.append("\n".join(cur).strip())
            cur = []
            found += 1
        cur.append(line)
    if cur:
        chunks.append("\n".join(cur).strip())
    return [c for c in chunks if c] if found else None


MD_HEAD = r"^#{1,6}\s+\S"
SEC_HEAD = r"^(\d+(\.\d+)*[.)]?\s+\S.{0,80}|[A-Z][A-Z0-9 \-:&]{3,80}|(Chapter|Section|Part)\s+\w+.*)$"


def recursive(text, size, overlap, seps=("\n\n", "\n", " ")):
    def rec(t, s):
        if len(t) <= size:
            return [t]
        if not s:
            return [t[i:i + size] for i in range(0, len(t), size)]
        out, cur = [], ""
        for p in t.split(s[0]):
            if len(p) > size:
                if cur:
                    out.append(cur)
                    cur = ""
                out += rec(p, s[1:])
                continue
            cand = cur + s[0] + p if cur else p
            if len(cand) <= size:
                cur = cand
            else:
                out.append(cur)
                cur = p
        if cur:
            out.append(cur)
        return out

    ch = [c for c in rec(text, seps) if c.strip()]
    if overlap and len(ch) > 1:
        ch = [ch[0]] + [ch[i - 1][-overlap:] + " " + ch[i] for i in range(1, len(ch))]
    return ch


def token_chunks(text, size, overlap):
    tok = get_model(MODELS[3]).tokenizer  # Member 3's tokenizer
    offs = tok(text, add_special_tokens=False, return_offsets_mapping=True,
               truncation=False, verbose=False)["offset_mapping"]
    step = max(1, size - overlap)
    out = []
    for i in range(0, len(offs), step):
        w = offs[i:i + size]
        out.append(text[w[0][0]:w[-1][1]])
        if i + size >= len(offs):
            break
    return out


def semantic_chunks(text, thr, max_chars=1500):
    sents = sentences(text)
    if len(sents) < 2:
        return sents
    E = embed(MODELS[1], tuple(sents))
    sims = (E[:-1] * E[1:]).sum(1)
    out, cur = [], [sents[0]]
    for s, sim in zip(sents[1:], sims):
        if sim < thr or len(" ".join(cur)) + len(s) > max_chars:
            out.append(" ".join(cur))
            cur = []
        cur.append(s)
    out.append(" ".join(cur))
    return out


# ---------------------------------------------------------------- 12 methods
@st.cache_data(show_spinner="Chunking...")
def build_all(text, pages, P):
    P = dict(P)
    sents = sentences(text)
    paras = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
    if len(paras) < 2:
        paras = [p.strip() for p in text.splitlines() if p.strip()]
    lines = [l for l in text.splitlines() if l.strip()]
    words = text.split()
    step = max(1, P["win"] - P["stride"])
    win = [" ".join(sents[i:i + P["win"]]) for i in range(0, max(1, len(sents) - P["win"] + P["stride"]), step)]
    size, ov = P["size"], P["overlap"]
    fixed = [text[i:i + size] for i in range(0, len(text), max(1, size - ov))]

    return {
        # Member 1
        "Fixed-size": (1, fixed),
        "Sentence-based": (1, group(sents, P["nsent"])),
        "Paragraph-based": (1, paras),
        # Member 2
        "Recursive character": (2, recursive(text, size, ov)),
        "Sliding-window": (2, win),
        "Word-based": (2, group(words, P["nwords"])),
        # Member 3
        "Token-based": (3, token_chunks(text, P["ntok"], P["tokov"])),
        "Page-based": (3, [p for p in pages if p.strip()]),
        "Line-based": (3, group(lines, P["nlines"], "\n")),
        # Member 4
        "Markdown/header": (4, split_headings(text, MD_HEAD) or recursive(text, size * 2, 0, ("\n\n",))),
        "Section-based": (4, split_headings(text, SEC_HEAD) or recursive(text, size, 0)),
        "Semantic": (4, semantic_chunks(text, P["thr"])),
    }


# ---------------------------------------------------------------- loading
def load(file):
    name = file.name.lower()
    if name.endswith(".pdf"):
        from pypdf import PdfReader
        pages = [(p.extract_text() or "") for p in PdfReader(file).pages]
    else:
        raw = file.read().decode("utf-8", errors="ignore")
        pages = raw.split("\f") if "\f" in raw else [raw[i:i + 3000] for i in range(0, len(raw), 3000)]
    return "\n".join(pages).strip(), tuple(pages)


def retrieve(model_name, chunks, q, k):
    E = embed(model_name, tuple(chunks))
    s = E @ embed_query(model_name, q)
    idx = np.argsort(-s)[:k]
    return [(int(i), float(s[i])) for i in idx]


def build_answer_prompt(chunks, question):
    context = "\n".join(chunks)
    return (
        "Answer the question using ONLY the context below. If the answer is not in the context, "
        "say 'Not found in the document.'\n\n"
        f"Context:\n{context}\n\nQuestion: {question}\nAnswer:"
    )


def generate_answer(provider, prompt, ollama_model):
    if provider == "Ollama (local, free)":
        response = requests.post(
            "http://localhost:11434/api/generate",
            json={"model": ollama_model, "prompt": prompt, "stream": False},
            timeout=120,
        )
        response.raise_for_status()
        return response.json()["response"]

    if provider == "Claude API":
        api_key = os.getenv("ANTHROPIC_API_KEY")
        if not api_key:
            try:
                api_key = st.secrets.get("ANTHROPIC_API_KEY")
            except StreamlitSecretNotFoundError:
                api_key = None
        if not api_key:
            raise ValueError("Set ANTHROPIC_API_KEY or add it to Streamlit secrets.")

        import anthropic

        client = anthropic.Anthropic(api_key=api_key)
        response = client.messages.create(
            model="claude-haiku-5-5",
            max_tokens=500,
            messages=[{"role": "user", "content": prompt}],
        )
        return "\n".join(block.text for block in response.content if hasattr(block, "text"))

    raise ValueError("Choose Ollama or Claude API to generate an answer.")


# ---------------------------------------------------------------- UI
st.title("RAG Chunking & Retrieval Lab")
st.caption("12 chunking methods • 4 embedding models • retrieval evaluation • optional answer generation")

with st.sidebar:
    st.header("Document")
    f = st.file_uploader("Upload TXT, Markdown or text-based PDF", type=["txt", "md", "pdf"])
    st.caption("Scanned PDFs need OCR before upload.")
    with st.expander("Chunking parameters", expanded=True):
        size = st.slider("Chunk size (chars)", 100, 2000, 500, 50)
        overlap = st.slider("Overlap (chars)", 0, 300, 50, 10)
        nsent = st.slider("Sentences per chunk", 1, 10, 4)
        win = st.slider("Sliding window (sentences)", 2, 12, 5)
        stride = st.slider("Window stride (sentences)", 1, 6, 2)
        nwords = st.slider("Words per chunk", 20, 400, 100, 10)
        ntok = st.slider("Tokens per chunk", 32, 500, 128, 8)
        tokov = st.slider("Token overlap", 0, 100, 16, 4)
        nlines = st.slider("Lines per chunk", 1, 30, 8)
        thr = st.slider("Semantic breakpoint similarity", 0.0, 1.0, 0.48, 0.01)
    k = st.slider("Top-K retrieved chunks", 1, 10, 5)
    st.header("Answer generation")
    answer_provider = st.selectbox(
        "Provider",
        ["None (retrieval only)", "Ollama (local, free)", "Claude API"],
    )
    ollama_model = "llama3.2"
    if answer_provider == "Ollama (local, free)":
        ollama_model = st.text_input("Ollama model", value="llama3.2")

if not f:
    st.info("Upload a document in the sidebar to begin.")
    st.stop()

text, pages = load(f)
if not text:
    st.error("No text could be extracted. If this is a scanned PDF, run OCR first.")
    st.stop()

params = tuple(dict(size=size, overlap=min(overlap, size - 1), nsent=nsent, win=win, stride=min(stride, win - 1),
                    nwords=nwords, ntok=ntok, tokov=min(tokov, ntok - 1), nlines=nlines, thr=thr).items())
methods = build_all(text, pages, params)

st.markdown(f"**Current document:** {f.name} • {len(text):,} characters • {len(pages)} page(s)")
t1, t2, t3, t4 = st.tabs(["Compare chunks", "Ask a question", "Evaluation", "Method notes"])

# ---- Compare
with t1:
    rows = [{"Member": m, "Method": n, "Embedding model": MODELS[m].split("/")[-1], "Chunks": len(c),
             "Avg chars": round(np.mean([len(x) for x in c])) if c else 0,
             "Min": min(map(len, c)) if c else 0, "Max": max(map(len, c)) if c else 0}
            for n, (m, c) in methods.items()]
    st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)
    for mem in range(1, 5):
        st.subheader(f"Member {mem} — {MODELS[mem].split('/')[-1]}")
        cols = st.columns(3)
        for col, (n, (m, c)) in zip(cols, [x for x in methods.items() if x[1][0] == mem]):
            with col:
                st.markdown(f"**{n}**")
                a, b = st.columns(2)
                a.metric("Chunks", len(c))
                b.metric("Avg chars", round(np.mean([len(x) for x in c])) if c else 0)
                for i, ch in enumerate(c[:15], 1):
                    with st.expander(f"Chunk {i} • {len(ch)} chars"):
                        st.text(ch)

# ---- Ask
with t2:
    q = st.text_input("Ask a question about the document")
    if q.strip():
        summary, details = [], {}
        progress = st.progress(0.0)
        with st.spinner("Embedding chunks..."):
            for j, (n, (m, c)) in enumerate(methods.items()):
                res = retrieve(MODELS[m], c, q, min(k, len(c))) if c else []
                details[n] = (m, c, res)
                summary.append({
                    "Member": m,
                    "Method": n,
                    "Model": MODELS[m].split("/")[-1],
                    "Top-1 score": round(res[0][1], 3) if res else 0,
                    "Top-1 preview": c[res[0][0]][:110].replace("\n", " ") if res else "",
                })
                progress.progress((j + 1) / len(methods))
        st.dataframe(pd.DataFrame(summary), width="stretch", hide_index=True)
        st.caption("Scores are only comparable within the same embedding model. Compare retrieved content, not raw scores, across members.")
        for n, (m, c, res) in details.items():
            with st.expander(f"{n} (Member {m}) — top {len(res)} chunks"):
                for rank, (i, s) in enumerate(res, 1):
                    st.markdown(f"**#{rank}** • chunk {i + 1} • score {s:.3f}")
                    st.text(c[i])

        selected_method = st.selectbox(
            "Chunking method to use for the answer",
            list(methods),
        )
        m, c, res = details[selected_method]
        if answer_provider == "None (retrieval only)":
            st.info("Retrieval-only mode is selected; no answer was generated.")
        elif st.button("Generate answer"):
            if not res:
                st.warning("This method has no chunks to use as context.")
            else:
                prompt = build_answer_prompt([c[i] for i, _ in res], q)
                try:
                    with st.spinner("Generating answer..."):
                        answer = generate_answer(answer_provider, prompt, ollama_model)
                    st.success(answer)
                except requests.RequestException:
                    st.error("Could not reach Ollama. Make sure Ollama is running at localhost:11434 and the selected model is available.")
                except ValueError as exc:
                    st.error(str(exc))
                except Exception as exc:
                    st.error(f"Answer generation failed: {exc}")

        st.subheader("Retrieved chunks used as sources")
        if res:
            for rank, (i, score) in enumerate(res, 1):
                with st.expander(f"Source {rank} • chunk {i + 1} • score {score:.3f}"):
                    st.text(c[i])
        else:
            st.info("No chunks are available for the selected method.")

# ---- Evaluation
with t3:
    st.write("One test case per line: `question || keyword1, keyword2`. A chunk counts as relevant if it contains the keywords.")
    raw = st.text_area("Test cases", value="", placeholder="What is the refund policy? || refund, 30 days", height=130)
    mode = st.radio("A chunk is relevant if it contains", ["all keywords", "any keyword"], horizontal=True)
    use_fixed_model = st.checkbox("Use one fixed embedding model for all 12 methods")
    fixed_model = None
    if use_fixed_model:
        fixed_model = st.selectbox(
            "Embedding model for all methods",
            list(MODELS.values()),
            format_func=lambda name: name.split("/")[-1],
        )
    cases = []
    for line in raw.splitlines():
        if "||" in line:
            qq, kw = line.split("||", 1)
            kws = [x.strip().lower() for x in kw.split(",") if x.strip()]
            if qq.strip() and kws:
                cases.append((qq.strip(), kws))
    if not cases:
        st.info("Add at least one test case to run the evaluation.")
    else:
        fn = all if mode == "all keywords" else any
        out = []
        prog = st.progress(0.0)
        for j, (n, (m, c)) in enumerate(methods.items()):
            eval_model = fixed_model or MODELS[m]
            hits, rrs, precisions, recalls = 0, [], [], []
            for qq, kws in cases:
                res = retrieve(eval_model, c, qq, min(k, len(c))) if c else []
                relevant = [i for i, chunk in enumerate(c) if fn(w in chunk.lower() for w in kws)]
                retrieved_relevant = sum(i in relevant for i, _ in res)
                rr = 0.0
                for rank, (i, _) in enumerate(res, 1):
                    if i in relevant:
                        rr = 1 / rank
                        break
                hits += rr > 0
                rrs.append(rr)
                precisions.append(retrieved_relevant / len(res) if res else 0.0)
                recalls.append(retrieved_relevant / len(relevant) if relevant else 0.0)
            out.append({
                "Member": m,
                "Method": n,
                "Embedding model": eval_model.split("/")[-1],
                f"Hit@{k}": round(hits / len(cases), 3),
                f"Precision@{k}": round(float(np.mean(precisions)), 3),
                f"Recall@{k}": round(float(np.mean(recalls)), 3),
                "MRR": round(float(np.mean(rrs)), 3),
                "Chunks": len(c),
                "Avg chars": round(np.mean([len(x) for x in c])) if c else 0,
            })
            prog.progress((j + 1) / len(methods))
        df = pd.DataFrame(out).sort_values("MRR", ascending=False)
        st.dataframe(df, width="stretch", hide_index=True)
        st.download_button(
            "Download results as CSV",
            data=df.to_csv(index=False).encode("utf-8"),
            file_name="rag_evaluation_results.csv",
            mime="text/csv",
        )
        st.bar_chart(df.set_index("Method")[[f"Hit@{k}", f"Precision@{k}", f"Recall@{k}", "MRR"]])
        st.caption(f"Best method on this document: **{df.iloc[0]['Method']}**. "
                   + ("All methods use the selected embedding model, isolating chunking effects."
                      if use_fixed_model else
                      "Each method is scored with its member's embedding model, so differences mix chunking and model effects."))

# ---- Notes
with t4:
    st.markdown("""
| # | Method | Member | Model | How it splits | Strength | Weakness |
|---|---|---|---|---|---|---|
| 1 | Fixed-size | 1 | all-MiniLM-L6-v2 | Every N characters, with overlap | Simple, predictable | Cuts mid-sentence |
| 2 | Sentence-based | 1 | all-MiniLM-L6-v2 | Groups of N sentences | Keeps sentences whole | Uneven topic coverage |
| 3 | Paragraph-based | 1 | all-MiniLM-L6-v2 | Blank-line paragraphs | Natural units | Sizes vary a lot |
| 4 | Recursive character | 2 | all-mpnet-base-v2 | Tries paragraph, line, word separators in turn | Good general default | Ignores meaning |
| 5 | Sliding-window | 2 | all-mpnet-base-v2 | Overlapping sentence windows | Boundary context preserved | Redundant chunks |
| 6 | Word-based | 2 | all-mpnet-base-v2 | Every N words | Even sizes | Cuts mid-sentence |
| 7 | Token-based | 3 | bge-small-en-v1.5 | Every N model tokens | Respects model input limits | Cuts mid-sentence |
| 8 | Page-based | 3 | bge-small-en-v1.5 | One chunk per page | Easy citation | Pages can be too large or mixed |
| 9 | Line-based | 3 | bge-small-en-v1.5 | Groups of N lines | Good for logs, lists, code | Fragile on wrapped PDF text |
| 10 | Markdown/header | 4 | bge-base-en-v1.5 | Splits at `#` headers | Preserves document structure | Needs real headers (falls back otherwise) |
| 11 | Section-based | 4 | bge-base-en-v1.5 | Splits at numbered or ALL-CAPS headings | Works on plain text and PDFs | Heading detection is heuristic |
| 12 | Semantic | 4 | bge-base-en-v1.5 | Breaks where adjacent-sentence similarity drops below the threshold | Topic-coherent chunks | Slower; threshold needs tuning |
""")
    st.info("Each method is embedded and searched with its assigned model, using normalised vectors and cosine similarity (BGE models get the standard query prefix). Ask a question to retrieve context and optionally generate an answer with Ollama or Claude.")
