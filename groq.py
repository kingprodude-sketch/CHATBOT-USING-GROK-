import os
os.environ["TRULENS_OTEL_TRACING"] = "0"
os.environ["TRANSFORMERS_VERBOSITY"] = "error"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

import streamlit as st
import tempfile
import random
import hashlib
import json
from llama_index.core import SimpleDirectoryReader, VectorStoreIndex, Settings, StorageContext, load_index_from_storage
from llama_index.llms.groq import Groq
from llama_index.core.embeddings import BaseEmbedding
from llama_index.core.node_parser import SentenceSplitter
from llama_index.readers.file import PyMuPDFReader
from fastembed import TextEmbedding
from trulens.apps.llamaindex import TruLlama
from trulens.core import TruSession, Feedback
from trulens.providers.litellm import LiteLLM
from dotenv import load_dotenv

load_dotenv("keys.env")


# ── Constants ─────────────────────────────────────────────────────────────────
GROK_API_KEY = [os.getenv("GROK_API_KEY")]
INDEX_CACHE_DIR = "./index_cache_v2"
MODEL_CACHE_DIR = "./model_cache"
DEFAULT_MODEL   = "llama-3.1-8b-instant"
EMBED_MODEL     = "BAAI/bge-small-en-v1.5"

# pull key from environment if available and not already in list
env_key = os.getenv("GROK_API_KEY")
if env_key and env_key not in GROK_API_KEY:
    GROK_API_KEY.append(env_key)

tru_session = TruSession()

# ── API Key Manager ───────────────────────────────────────────────────────────
class APIKeyManager:
    def __init__(self, keys):
        self.keys = list(set(keys))    # deduplicate keys
        random.shuffle(self.keys)
        self.index = 0
        self.failed_keys = set()

    def current_key(self):
        return self.keys[self.index] if self.keys else None

    def rotate(self):
        # find the next non-failed key by wrapping around
        for _ in range(len(self.keys)):
            self.index = (self.index + 1) % len(self.keys)
            if self.keys[self.index] not in self.failed_keys:
                return self.keys[self.index]
        return None

    def mark_failed(self, key):
        self.failed_keys.add(key)
        return self.rotate()

    def add_key(self, key):
        # add a new key to the pool if it's valid and not a duplicate
        if key and key not in self.keys:
            self.keys.append(key)
            return True
        return False

    def all_failed(self):
        return len(self.failed_keys) >= len(self.keys)

# ── Local Embedding Model (FastEmbed — runs offline, no API needed) ───────────
@st.cache_resource
def _get_fastembed_model():
    return TextEmbedding(model_name=EMBED_MODEL, cache_dir=MODEL_CACHE_DIR)

class LocalFastEmbed(BaseEmbedding):
    """
    Custom FastEmbed wrapper to bypass LlamaIndex dependency issues on Python 3.13.
    Runs fully locally so embeddings never consume API quota.
    """
    def __init__(self, **kwargs):
        # pass the model name to the base class if not provided
        kwargs.setdefault("model_name", EMBED_MODEL)
        super().__init__(**kwargs)
        self._model = _get_fastembed_model()

    def _get_query_embedding(self, query: str):
        return list(next(self._model.query_embed(query)))

    def _get_text_embedding(self, text: str):
        return list(next(self._model.embed([text])))

    async def _aget_query_embedding(self, query: str):
        return self._get_query_embedding(query)

    async def _aget_text_embedding(self, text: str):
        return self._get_text_embedding(text)

# ── Core Settings ─────────────────────────────────────────────────────────────
def apply_settings(api_key):
    # local embeddings always, LLM only when key exists
    Settings.embed_model  = LocalFastEmbed()
    Settings.chunk_size   = 1024
    Settings.chunk_overlap = 90
    if api_key:
        Settings.llm = Groq(api_key=api_key, model=DEFAULT_MODEL)

def get_query_engine(index):
    # creates a fresh query engine tied to the currently active API key
    key = st.session_state.key_manager.current_key()
    return index.as_query_engine(
        similarity_top_k=3,
        llm=Groq(api_key=key, model=DEFAULT_MODEL),
        embed_model=LocalFastEmbed(),
    )

# ── TruLens Feedback Functions (cached — only built once) ─────────────────────
@st.cache_resource
def get_feedback_functions():
    provider = LiteLLM(model_engine=f"groq/{DEFAULT_MODEL}")
    return [
        Feedback(provider.groundedness_measure_with_cot_reasons, name="Groundedness").on_input_output(),
        Feedback(provider.relevance_with_cot_reasons,            name="Answer Relevance").on_input_output(),
        Feedback(provider.context_relevance_with_cot_reasons,    name="Context Relevance").on_input_output(),
    ]

def init_trulens(query_engine):
    # wraps the query engine with TruLens so every query gets evaluated
    return TruLlama(
        query_engine,
        app_name="Med-Buddy",
        app_version="v2-groq",
        feedbacks=get_feedback_functions()
    )

# ── Query with Key Rotation + Response Cache ──────────────────────────────────
def query_with_fallback(index, prompt):
    # response cache - same question asked twice returns instantly without API call
    if prompt in st.session_state.response_cache:
        return st.session_state.response_cache[prompt]

    # build query engine + trulens recorder if not already done
    if not st.session_state.query_engine:
        st.session_state.query_engine  = get_query_engine(index)
        st.session_state.tru_recorder  = init_trulens(st.session_state.query_engine)

    km = st.session_state.key_manager
    for attempt in range(len(km.keys)):
        try:
            with st.session_state.tru_recorder as recording:
                result = str(st.session_state.query_engine.query(prompt))
            st.session_state.response_cache[prompt] = result
            return result

        except Exception as e:
            if any(w in str(e).lower() for w in ["quota", "limit", "429", "exhausted"]):
                st.warning(f"Groq quota reached (attempt {attempt+1}/{len(km.keys)}). Rotating key...")
                if not km.mark_failed(km.current_key()):
                    return "All Groq keys exhausted. Please add a new key in the sidebar."
                # re-init engine + recorder with new key
                apply_settings(km.current_key())
                st.session_state.query_engine = get_query_engine(index)
                st.session_state.tru_recorder = init_trulens(st.session_state.query_engine)
 
    return "All Groq keys failed. Please check your credentials."

# ── PDF Indexing with Persistent Checkpointing ────────────────────────────────
def build_index(file_bytes):
    """
    Builds or resumes a vector index for the PDF.
    Uses MD5 hash to detect if the same PDF was indexed before — if so loads from disk.
    Checkpoints every batch so indexing can resume after a crash.
    """
    pdf_hash    = hashlib.md5(file_bytes).hexdigest()
    persist_dir = os.path.join(INDEX_CACHE_DIR, pdf_hash)
    ckpt_file   = os.path.join(persist_dir, "checkpoint.json")
    os.makedirs(persist_dir, exist_ok=True)

    # load completed index from disk if it exists
    if os.path.exists(os.path.join(persist_dir, "default__vector_store.json")):
        try:
            with open(ckpt_file) as f:
                if json.load(f).get("completed"):
                    st.sidebar.success("Loaded existing index from disk!")
                    return load_index_from_storage(StorageContext.from_defaults(persist_dir=persist_dir))
        except (FileNotFoundError, json.JSONDecodeError):
            pass

    # write pdf bytes to temp file so readers can access it by path
    with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
        tmp.write(file_bytes)
        tmp_path = tmp.name

    try:
        # PyMuPDFReader is faster and more accurate - fall back to SimpleDirectoryReader if it fails
        try:
            documents = PyMuPDFReader().load_data(file_path=tmp_path)
        except Exception:
            documents = SimpleDirectoryReader(input_files=[tmp_path]).load_data()
    finally:
        os.remove(tmp_path)

    # chunk documents into nodes
    nodes       = SentenceSplitter(chunk_size=Settings.chunk_size).get_nodes_from_documents(documents)
    total_nodes = len(nodes)
    last_idx    = -1
    index       = VectorStoreIndex([], embed_model=LocalFastEmbed())

    # resume from checkpoint if one exists
    if os.path.exists(ckpt_file):
        try:
            with open(ckpt_file) as f:
                last_idx = json.load(f).get("last_indexed_idx", -1)
            index = load_index_from_storage(StorageContext.from_defaults(persist_dir=persist_dir))
        except Exception:
            pass

    # embed and index in batches of 50 with progress bar
    progress = st.sidebar.progress(0, text="Indexing...")
    for i in range(last_idx + 1, total_nodes, 50):
        batch = nodes[i: i + 50]
        progress.progress(int(i / total_nodes * 100), text=f"Embedding {i}/{total_nodes}...")
        try:
            index.insert_nodes(batch)
            index.storage_context.persist(persist_dir=persist_dir)
            with open(ckpt_file, "w") as f:
                json.dump({"last_indexed_idx": i + len(batch) - 1, "completed": i + len(batch) >= total_nodes}, f)
        except Exception as e:
            st.sidebar.error(f"Indexing error: {e}")
            return index

    progress.progress(100, text="Done!")
    return index

# ── Session State Init (runs only once) ───────────────────────────────────────
if "initialized" not in st.session_state:
    st.session_state.update({
        "key_manager":      APIKeyManager(GROK_API_KEY),
        "messages":         {},
        "response_cache":   {},
        "current_pdf_hash": None,
        "index":            None,
        "query_engine":     None,
        "tru_recorder":     None,
        "initialized":      True,
    })

apply_settings(st.session_state.key_manager.current_key())

# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.title("Control Panel")
    uploaded_file = st.file_uploader("Upload PDF", type="pdf")

    if uploaded_file:
        file_bytes = uploaded_file.read()
        pdf_hash   = hashlib.md5(file_bytes).hexdigest()
        # only re-index if a different PDF is uploaded
        if st.session_state.current_pdf_hash != pdf_hash:
            st.session_state.index            = build_index(file_bytes)
            st.session_state.current_pdf_hash = pdf_hash
            st.session_state.query_engine     = None
            st.session_state.messages.setdefault(pdf_hash, [])

    st.divider()
    with st.expander("Groq API Key Management"):
        new_key = st.text_input("New Groq API Key", type="password")
        if st.button("Add Key"):
            if st.session_state.key_manager.add_key(new_key):
                st.success("Key added!")
                st.rerun()
            else:
                st.warning("Invalid or duplicate key.")

        km = st.session_state.key_manager
        for i, k in enumerate(km.keys):
            masked = f"{k[:4]}...{k[-4:]}"
            if k in km.failed_keys:    st.error(f"#{i+1}: {masked} — exhausted")
            elif i == km.index:        st.success(f"#{i+1}: {masked} — active")
            else:                      st.info(f"#{i+1}: {masked} — standby")

    st.divider()
    # average TruLens scores across all queries so far
    try:
        df, _ = tru_session.get_records_and_feedback(app_ids=["Med-Buddy"])
        if not df.empty:
            st.metric("Avg Groundedness",    f"{df['Groundedness'].mean():.2f}"    if 'Groundedness'    in df else "N/A")
            st.metric("Avg Answer Relevance", f"{df['Answer Relevance'].mean():.2f}" if 'Answer Relevance' in df else "N/A")
    except Exception:
        pass

    if st.button("Clear Chat"):
        st.session_state.response_cache = {}
        st.session_state.messages       = {}
        st.rerun()

    if st.button("Clean Index Cache"):
        import shutil
        shutil.rmtree(INDEX_CACHE_DIR, ignore_errors=True)
        os.makedirs(INDEX_CACHE_DIR, exist_ok=True)
        st.success("Cache cleared!")

    if st.button("Full Reset"):
        st.session_state.clear()
        st.rerun()

# ── Chat Interface ────────────────────────────────────────────────────────────
st.title("Med-Buddy")
pdf_hash      = st.session_state.current_pdf_hash
chat_messages = st.session_state.messages.get(pdf_hash, [])

for msg in chat_messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

if prompt := st.chat_input("Ask something..."):
    with st.chat_message("user"):
        st.markdown(prompt)
    if pdf_hash:
        st.session_state.messages[pdf_hash].append({"role": "user", "content": prompt})

    if not st.session_state.index:
        response_text = "Please upload a PDF first."
    else:
        with st.spinner("Thinking..."):
            response_text = query_with_fallback(st.session_state.index, prompt)

    with st.chat_message("assistant"):
        st.markdown(response_text)
        # show TruLens scores for this response
        if st.session_state.tru_recorder and pdf_hash:
            with st.expander("TruLens Evaluation Scores"):
                try:
                    records, _ = tru_session.get_records_and_feedback(app_ids=["Med-Buddy"])
                    if not records.empty:
                        latest = records.iloc[-1]
                        cols   = st.columns(3)
                        for col, metric in zip(cols, ["Groundedness", "Answer Relevance", "Context Relevance"]):
                            score = latest.get(metric)
                            col.metric(metric, f"{score:.2f}" if score is not None else "N/A")
                except Exception:
                    st.info("Scores calculating... refresh in a moment.")

    if pdf_hash:
        st.session_state.messages[pdf_hash].append({"role": "assistant", "content": response_text})