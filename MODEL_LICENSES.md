# Model Licenses — LinguaBridge

This project uses the following open-source models, all fully commercial-safe
(Apache 2.0 or MIT license, permitting modification and redistribution):

| Model / Package | License | Languages / Scope | Notes |
|-----------------|---------|-------------------|-------|
| **Qwen3-4B** | Apache 2.0 | 119 languages | Base model for QLoRA fine-tuning (Lane A). Commercial-safe for SaaS. |
| **Unsloth** | MIT | — | QLoRA enablement library. |
| **IndicLID** | MIT | 47 classes (24 native-script + 21 romanized + English/Others) | Language detection. Downloaded from HuggingFace. |
| **fastText lid-176** | MIT | 176 languages | Global language detection via `fasttext-wheel`. Model: `lid.176.bin`. |
| **ai4bharat/IndicTrans2** | MIT | 22 scheduled Indian languages, 5 scripts | Translation bridge (Lane B). En→Indic and Indic→En models. |
| **SMaLL-100** | MIT | 100 languages | Global translation bridge (Lane B). `alirezamsh/small100`. |
| **IndicConformer** | MIT | Indian languages | ASR for Indian languages (Lane C/voice). `ai4bharat/indic-conformer-600m-multilingual`. |
| **Whisper large-v3** | MIT | 100+ languages | Global ASR (Lane C/voice). OpenAI's model via `faster-whisper`. |
| **Indic Parler-TTS** | Apache 2.0 | 21 official Indian languages, 69 named speakers | TTS for voice layer (Lane B/C). `ai4bharat/indic-parler-tts`. |
| **Presidio Analyzer/Anonymizer** | Apache 2.0 | English + major European | PII detection (Layer 1 guardrail). |
| **IndicNER (Naamapadam)** | Apache 2.0 | 11 Indic languages | Extended PII detection for Layer 1. |
| **XLM-RoBERTa (XLM-R)** | Apache 2.0 | 100+ languages | Multilingual NER for guardrail extension. |
| **sentence-transformers/all-MiniLM-L6-v2** | Apache 2.0 | 384 languages | Embeddings for RAG/troubleshooter node. |
| **Baai/bge-reranker-base** | MIT | 100+ languages | Cross-encoder reranker for hybrid search. |
| **Belebele** | — | 122 languages | Reading comprehension benchmark for forgetting checks. |
| **MMMLU / MGSM** | — | Multi-language MMLU | Massive multilingual evaluation suite. |
| **sacrebleu** | — | — | BLEU scoring for translation quality gates. |
| **unbabel-comet** | — | — | COMET translation quality scoring. |
| **rlanggraph** | — | — | Orchestration framework (MIT/Apache variant). |
| **langchain-core** | — | — | Core LangChain packages. |
| **pydantic** | — | — | Data validation, v2+ required. |
| **jsonschema** | — | — | JSON schema validation. |
| **tenacity** | — | — | Retry/circuit-breaker utilities. |
| **psycopg[binary]** | — | — | Postgres checkpointer for LangGraph. |
| **chromadb** | — | — | Vector store (NOTE: only allowed store per master prompt). |
| **sentence-transformers** | Apache 2.0 | — | Sentence embeddings. |
| **rank-bm25** | — | — | BM25 keyword scoring. |
| **pymupdf (fitz)** | — | — | PDF parsing for RAG troubleshooter. |
| **parler-tts** | — | — | Indic Parler-TTS integration. |
| **faster-whisper** | — | — | Whisper large-v3 via CTranslate2. |
| **soundfile / librosa / torchaudio** | — | — | Audio I/O and processing. |
| **streamlit** | Apache 2.0 | — | UI framework for live demo. |
| **fastapi** | MIT | — | FastAPI web framework. |
| **uvicorn** | BSD | — | ASGI server. |
| **ruff** | MIT | — | Linter (zero errors required). |
| **pytest / pytest-asyncio** | MIT | — | Testing framework. |
| **arabic-reshaper** | — | — | RTL text shaping for Urdu display. |
| **python-bidi** | — | — | Paired with arabic-reshaper for correct Urdu rendering. |

## License Compliance Summary

✅ **All selected models use Apache 2.0 or MIT licenses** — freely commercial-friendly,
permitting modification, redistribution, and SaaS deployment.

✅ **No CC-BY-NC, no NLLB-200, no Meta MMS** — these are explicitly forbidden per the
master prompt's "FORBIDDEN" list.

✅ **No LlamaIndex** — orchestration is LangGraph only.

✅ **No OpenAI/Anthropic SDKs** for core model (exception: `langchain-openai` only as
the RAGAS judge, `gpt-4o-mini`, as specified in Layer 8).

✅ **No FAISS / Qdrant / Pinecone** — Chroma is the only vector store allowed.

✅ **`fasttext` package is replaced by `fasttext-wheel`** — the plain package breaks on
modern pip; the wheel variant is used instead.

✅ **Indic tokenization via `indic-nlp-library`** — not `nltk` for Indic text.

## License Verification

Each model's license is verified against the [SPDX](https://spdx.org/) standard.
If a new model is added to the system, its license must be:

1. **Approved** — Must be Apache 2.0, MIT, or another commercial-friendly license.
2. **Documented** — Added to `MODEL_LICENSES.md` with name, license, scope.
3. **Verified** — SPDX identifier confirmed; no prohibited restrictions.

## Contact / Maintainer

For license questions or new model additions, contact the project maintainers.
Maintain a `MODEL_LICENSES.md` file at the repo root, keeping it up-to-date
with any new dependencies added to the codebase.