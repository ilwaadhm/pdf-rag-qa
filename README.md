# doc-qa — Ask questions about a PDF with an LLM

A small command-line tool that reads a PDF, finds the passages relevant to your question, and asks Claude to answer using only those passages, with page citations.

```
$ python doc_qa.py lab_report.pdf -q "How long does the battery last?"
Loaded 'lab_report.pdf': 3 pages, 3 chunks.

Battery life improved from 2 to 5 hours after switching to LiFePO4 cells [p. 2].
```

## How it works

This is a minimal **retrieval-augmented generation (RAG)** pipeline:

1. **Extract**: pull the text out of each page with `pypdf`.
2. **Chunk**: split pages into ~800-character overlapping chunks. Chunks never cross pages, so every chunk knows its page number.
3. **Retrieve**: rank chunks against the question with **BM25** (implemented from scratch, about 30 lines) and keep the top *k*.
4. **Generate**: send only those chunks plus the question to Claude, with a system prompt that says to answer from the excerpts only, cite pages, and say so when the answer isn't there.

Why retrieve instead of sending the whole PDF? It keeps requests cheap and fast, works for documents bigger than the model's context window, and makes the answer traceable to specific pages.

## Setup

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
export ANTHROPIC_API_KEY="sk-ant-..."   # Windows: set ANTHROPIC_API_KEY=sk-ant-...
```

Get an API key at https://console.anthropic.com.

## Usage

```bash
python doc_qa.py report.pdf                                   # interactive: ask several questions
python doc_qa.py report.pdf -q "What are the main findings?"  # one question
python doc_qa.py report.pdf -q "..." --show-context           # also print the retrieved excerpts
python doc_qa.py report.pdf -q "..." --dry-run                # retrieval only, no API call (free)
python doc_qa.py report.pdf -k 8 --chunk-size 1200            # tune retrieval
```

| Option | Default | Meaning |
|---|---|---|
| `-k, --top-k` | 5 | Chunks sent to the model |
| `--chunk-size` | 800 | Characters per chunk |
| `--model` | `claude-sonnet-5-5` | Model (or set `DOC_QA_MODEL`) |

## Limitations

- Scanned PDFs have no text layer. Run them through OCR first (e.g. `ocrmypdf`).
- BM25 matches keywords, so a question worded very differently from the document can miss. Embeddings fix that (see below).
- Each question is answered independently; there is no chat memory.

## Ideas to extend it

- **Semantic search**: replace or combine BM25 with embeddings (e.g. `sentence-transformers`) and compare accuracy.
- **Multiple PDFs**: index a whole folder and cite `file + page`.
- **Web UI**: wrap it in Streamlit or Gradio.
- **Conversation memory**: keep earlier turns so follow-up questions work.
- **Evaluation**: write 20 question/answer pairs for a document and measure how often the right page is retrieved.
