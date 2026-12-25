# DocuMind AI — Cognitive Document Assistant

DocuMind AI is a cognitive document assistant that answers questions from
uploaded PDFs. It runs a full retrieval-augmented generation (RAG) pipeline:
documents are parsed, split into overlapping chunks, indexed, and the most
relevant passages are retrieved to ground every answer — with sources cited.

Built by [Karan Raj](https://github.com/karan3020raj) — B.Tech CSE (AI/ML), 2026.

## How it works

```
PDF upload
   │
   ▼
Text extraction (pdf-parse)
   │
   ▼
Chunking (~900 chars, 150-char overlap, sentence-aware)
   │
   ▼
TF-IDF index over all chunks
   │
   ▼
Question ──► top-k retrieval ──► grounded answer + cited sources
                                      │
                                      ├─ Gemini API (if GEMINI_API_KEY is set)
                                      └─ extractive answer (no key needed)
```

- **Retrieval:** TF-IDF scoring over an inverted index, so the assistant only
  answers from what the document actually says.
- **Generation:** with a Google Gemini API key, answers are generated from the
  retrieved passages only, with `[1]`, `[2]` style citations. Without a key,
  it falls back to quoting the most relevant passages — the app still runs
  end-to-end with zero external services.
- **Persistence:** documents, chunks and chat history are stored in a local
  JSON store (`data/store.json`, created at runtime).

## Tech stack

| Layer    | Technology                          |
|----------|-------------------------------------|
| Backend  | Node.js, Express                    |
| Uploads  | Multer (in-memory, 15 MB limit)     |
| PDF      | pdf-parse                           |
| Retrieval| Custom TF-IDF inverted index        |
| LLM      | Google Gemini API (optional)        |
| Frontend | Vanilla HTML/CSS/JS, responsive UI  |

## Run locally

```bash
git clone https://github.com/karan3020raj/documind-ai.git
cd documind-ai
npm install
npm start
# open http://localhost:3000
```

Optional — enable generated answers:

```bash
cp .env.example .env   # then add your GEMINI_API_KEY
GEMINI_API_KEY=your_key npm start
```

## API

| Method | Endpoint              | Description                              |
|--------|-----------------------|------------------------------------------|
| GET    | `/api/health`         | Status, document count, Gemini on/off    |
| GET    | `/api/documents`      | List indexed documents                   |
| POST   | `/api/documents`      | Upload a PDF (`file` form field)         |
| DELETE | `/api/documents/:id`  | Remove a document and its chunks         |
| POST   | `/api/chat`           | Ask `{ "question": "..." }`, get a grounded answer with sources |
| GET    | `/api/chats`          | Recent chat history                      |

## Roadmap

- [ ] Vector embeddings (Gemini embeddings + cosine similarity) alongside TF-IDF
- [ ] Multi-document conversations with per-document filters
- [ ] User accounts and per-user document libraries
- [ ] Streaming answers in the UI

## License

MIT
