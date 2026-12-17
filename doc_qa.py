"""
doc_qa.py - Ask questions about a PDF using an LLM.

Pipeline:
  1. Extract text from the PDF, page by page        (pypdf)
  2. Split pages into overlapping chunks            (keeps page numbers)
  3. Rank chunks against the question with BM25     (no extra ML libs needed)
  4. Send the top chunks + question to Claude       (anthropic SDK)
  5. Print the answer with page citations

Usage:
  python doc_qa.py report.pdf                      # interactive mode
  python doc_qa.py report.pdf -q "What is the main finding?"
  python doc_qa.py report.pdf -q "..." --show-context   # see what was retrieved
  python doc_qa.py report.pdf -q "..." --dry-run        # retrieval only, no API call
"""

from __future__ import annotations

import argparse
import math
import os
import re
import sys
from collections import Counter
from dataclasses import dataclass

from pypdf import PdfReader

DEFAULT_MODEL = os.environ.get("DOC_QA_MODEL", "claude-sonnet-5-5")

SYSTEM_PROMPT = """You answer questions about a document using ONLY the excerpts provided.
Rules:
- Base every claim on the excerpts. Do not use outside knowledge.
- Cite the page(s) you used in square brackets, e.g. [p. 3] or [pp. 4-5].
- If the excerpts don't contain the answer, say so plainly instead of guessing.
- Be concise."""


# ---------------------------------------------------------------- 1. Extract

def extract_pages(pdf_path: str) -> list[tuple[int, str]]:
    """Return a list of (page_number, text). Page numbers start at 1."""
    reader = PdfReader(pdf_path)
    pages = []
    for i, page in enumerate(reader.pages, start=1):
        text = page.extract_text() or ""
        text = re.sub(r"[ \t]+", " ", text)          # collapse runs of spaces
        text = re.sub(r"\n{3,}", "\n\n", text).strip()
        if text:
            pages.append((i, text))
    return pages


# ------------------------------------------------------------------ 2. Chunk

@dataclass
class Chunk:
    id: int
    page: int
    text: str


def chunk_pages(pages: list[tuple[int, str]], size: int = 800, overlap: int = 150) -> list[Chunk]:
    """Split each page into ~`size`-character chunks that overlap by `overlap`.

    Chunks never cross page boundaries, so every chunk maps to exactly one page
    and citations stay accurate. Cuts are moved back to the nearest sentence or
    word boundary so we don't slice words in half.
    """
    chunks: list[Chunk] = []
    for page_no, text in pages:
        start = 0
        while start < len(text):
            end = min(start + size, len(text))
            if end < len(text):
                window = text[start:end]
                cut = max(window.rfind(". "), window.rfind("\n"))
                if cut > size * 0.5:
                    end = start + cut + 1
                else:
                    space = window.rfind(" ")
                    if space > 0:
                        end = start + space
            piece = text[start:end].strip()
            if piece:
                chunks.append(Chunk(id=len(chunks), page=page_no, text=piece))
            if end >= len(text):
                break
            start = max(end - overlap, start + 1)
    return chunks


# --------------------------------------------------------------- 3. Retrieve

STOPWORDS = set("""a an and are as at be by for from has have how in is it its of on or
that the this to was were what when where which who why will with does did do
can could should would about into than then there these those""".split())


def tokenize(text: str) -> list[str]:
    return [t for t in re.findall(r"[a-zA-Z0-9æøåÆØÅ]+", text.lower()) if t not in STOPWORDS]


class BM25:
    """Classic Okapi BM25 ranking - the same idea search engines used for decades.

    score(q, d) = sum over query terms t of
        idf(t) * tf(t,d) * (k1 + 1) / (tf(t,d) + k1 * (1 - b + b * |d| / avgdl))
    """

    def __init__(self, docs: list[str], k1: float = 1.5, b: float = 0.75):
        self.k1, self.b = k1, b
        self.doc_tokens = [tokenize(d) for d in docs]
        self.doc_tf = [Counter(toks) for toks in self.doc_tokens]
        self.doc_len = [len(toks) for toks in self.doc_tokens]
        self.avgdl = sum(self.doc_len) / max(len(self.doc_len), 1)
        n = len(docs)
        df = Counter(term for toks in self.doc_tokens for term in set(toks))
        self.idf = {t: math.log(1 + (n - f + 0.5) / (f + 0.5)) for t, f in df.items()}

    def scores(self, query: str) -> list[float]:
        q = tokenize(query)
        out = []
        for tf, dl in zip(self.doc_tf, self.doc_len):
            s = 0.0
            for t in q:
                if t not in tf:
                    continue
                f = tf[t]
                s += self.idf[t] * f * (self.k1 + 1) / (f + self.k1 * (1 - self.b + self.b * dl / self.avgdl))
            out.append(s)
        return out


def retrieve(index: BM25, chunks: list[Chunk], question: str, k: int = 5) -> list[Chunk]:
    scores = index.scores(question)
    ranked = sorted(range(len(chunks)), key=lambda i: scores[i], reverse=True)
    top = [chunks[i] for i in ranked[:k] if scores[i] > 0]
    # Fallback: if nothing matched (e.g. "summarise this"), use the start of the doc.
    if not top:
        top = chunks[:k]
    return sorted(top, key=lambda c: (c.page, c.id))   # keep document order


def build_context(selected: list[Chunk]) -> str:
    return "\n\n".join(f"<excerpt page=\"{c.page}\">\n{c.text}\n</excerpt>" for c in selected)


# -------------------------------------------------------------------- 4. Ask

def ask_llm(question: str, context: str, model: str = DEFAULT_MODEL) -> str:
    try:
        import anthropic
    except ImportError:
        sys.exit("The 'anthropic' package is missing. Run: pip install -r requirements.txt")
    if not os.environ.get("ANTHROPIC_API_KEY"):
        sys.exit("Set the ANTHROPIC_API_KEY environment variable first (see README).")

    client = anthropic.Anthropic()
    response = client.messages.create(
        model=model,
        max_tokens=1024,
        system=SYSTEM_PROMPT,
        messages=[{
            "role": "user",
            "content": f"Document excerpts:\n\n{context}\n\nQuestion: {question}",
        }],
    )
    return "".join(block.text for block in response.content if block.type == "text")


# --------------------------------------------------------------------- CLI

def answer(question: str, index: BM25, chunks: list[Chunk], args) -> None:
    selected = retrieve(index, chunks, question, k=args.top_k)
    context = build_context(selected)

    if args.show_context or args.dry_run:
        pages = sorted({c.page for c in selected})
        print(f"\n--- Retrieved {len(selected)} chunks from pages {pages} ---")
        for c in selected:
            preview = c.text[:200].replace("\n", " ")
            print(f"[p. {c.page}] {preview}{'...' if len(c.text) > 200 else ''}")
        print("---")
    if args.dry_run:
        return

    print("\n" + ask_llm(question, context, model=args.model) + "\n")


def main() -> None:
    p = argparse.ArgumentParser(description="Ask questions about a PDF using Claude.")
    p.add_argument("pdf", help="Path to the PDF file")
    p.add_argument("-q", "--question", help="Ask one question and exit (otherwise interactive)")
    p.add_argument("-k", "--top-k", type=int, default=5, help="Number of chunks to send (default 5)")
    p.add_argument("--chunk-size", type=int, default=800, help="Characters per chunk (default 800)")
    p.add_argument("--model", default=DEFAULT_MODEL, help=f"Model name (default {DEFAULT_MODEL})")
    p.add_argument("--show-context", action="store_true", help="Print the retrieved excerpts")
    p.add_argument("--dry-run", action="store_true", help="Only run retrieval; don't call the API")
    args = p.parse_args()

    if not os.path.isfile(args.pdf):
        sys.exit(f"File not found: {args.pdf}")

    pages = extract_pages(args.pdf)
    if not pages:
        sys.exit("No text found. The PDF may be scanned images - try OCR first (e.g. ocrmypdf).")
    chunks = chunk_pages(pages, size=args.chunk_size)
    index = BM25([c.text for c in chunks])
    print(f"Loaded '{os.path.basename(args.pdf)}': {len(pages)} pages, {len(chunks)} chunks.")

    if args.question:
        answer(args.question, index, chunks, args)
        return

    print("Ask a question (empty line or Ctrl+C to quit).")
    try:
        while True:
            q = input("\n> ").strip()
            if not q:
                break
            answer(q, index, chunks, args)
    except (KeyboardInterrupt, EOFError):
        pass
    print("Bye!")


if __name__ == "__main__":
    main()
