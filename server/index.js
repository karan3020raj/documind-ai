'use strict';

/**
 * DocuMind AI — Cognitive Document Assistant
 *
 * A retrieval-augmented generation (RAG) pipeline:
 *   PDF upload -> text extraction -> chunking -> TF-IDF indexing
 *   -> question -> top-k retrieval -> grounded answer
 *
 * Answers are generated with the Google Gemini API when
 * GEMINI_API_KEY is set. Without a key the assistant answers
 * extractively, quoting the most relevant passages, so the app
 * runs end-to-end with zero external services.
 */

const express = require('express');
const multer = require('multer');
const pdfParse = require('pdf-parse');
const fs = require('fs');
const path = require('path');
const crypto = require('crypto');

const app = express();
const PORT = process.env.PORT || 3000;
const DATA_DIR = path.join(__dirname, '..', 'data');
const STORE_FILE = path.join(DATA_DIR, 'store.json');

app.use(express.json({ limit: '2mb' }));
app.use(express.static(path.join(__dirname, '..', 'public')));

const upload = multer({
  storage: multer.memoryStorage(),
  limits: { fileSize: 15 * 1024 * 1024 },
  fileFilter: (req, file, cb) => {
    if (file.mimetype === 'application/pdf') return cb(null, true);
    cb(new Error('Only PDF files are supported.'));
  },
});

/* ------------------------------------------------------------------ */
/* Store: documents, chunks and chat history persisted to a JSON file */
/* ------------------------------------------------------------------ */

let store = { documents: [], chats: [] };

function loadStore() {
  try {
    store = JSON.parse(fs.readFileSync(STORE_FILE, 'utf8'));
  } catch {
    store = { documents: [], chats: [] };
  }
}

function saveStore() {
  fs.mkdirSync(DATA_DIR, { recursive: true });
  fs.writeFileSync(STORE_FILE, JSON.stringify(store, null, 2));
}

loadStore();

/* ------------------------------------------------------- */
/* Text processing: cleaning, chunking, TF-IDF retrieval   */
/* ------------------------------------------------------- */

const STOP_WORDS = new Set(
  ('a an the and or but if then else of at by for with about into through ' +
    'after over between out against during without before under around among ' +
    'is are was were be been being have has had do does did will would shall ' +
    'should may might must can could i you he she it we they this that these ' +
    'those what which who whom whose when where why how as to from in on').split(' ')
);

function tokenize(text) {
  return text
    .toLowerCase()
    .replace(/[^a-z0-9\s]/g, ' ')
    .split(/\s+/)
    .filter((w) => w.length > 2 && !STOP_WORDS.has(w));
}

/** Split extracted text into overlapping chunks of ~900 characters. */
function chunkText(text, size = 900, overlap = 150) {
  const clean = text.replace(/\s+/g, ' ').trim();
  const chunks = [];
  let start = 0;
  while (start < clean.length) {
    let end = Math.min(start + size, clean.length);
    if (end < clean.length) {
      const lastStop = clean.lastIndexOf('. ', end);
      if (lastStop > start + size / 2) end = lastStop + 1;
    }
    chunks.push(clean.slice(start, end).trim());
    if (end >= clean.length) break;
    start = Math.max(end - overlap, start + 1);
  }
  return chunks.filter((c) => c.length > 40);
}

/** Build an inverted index with document frequencies for TF-IDF. */
function buildIndex(documents) {
  const df = new Map();
  const chunkTokens = [];
  documents.forEach((doc) => {
    doc.chunks.forEach((chunk, i) => {
      const tokens = tokenize(chunk);
      chunkTokens.push({ docId: doc.id, docName: doc.name, chunkIndex: i, text: chunk, tokens });
      new Set(tokens).forEach((t) => df.set(t, (df.get(t) || 0) + 1));
    });
  });
  return { df, chunkTokens, total: chunkTokens.length };
}

/** Rank chunks against a question using TF-IDF cosine-style scoring. */
function retrieve(question, topK = 4) {
  const { df, chunkTokens, total } = buildIndex(store.documents);
  if (!total) return [];
  const qTokens = tokenize(question);
  if (!qTokens.length) return [];

  const scored = chunkTokens.map((chunk) => {
    const tf = new Map();
    chunk.tokens.forEach((t) => tf.set(t, (tf.get(t) || 0) + 1));
    let score = 0;
    qTokens.forEach((t) => {
      if (!tf.has(t)) return;
      const idf = Math.log(1 + total / (1 + (df.get(t) || 0)));
      score += (tf.get(t) / chunk.tokens.length) * idf;
    });
    return { ...chunk, score };
  });

  return scored
    .filter((c) => c.score > 0)
    .sort((a, b) => b.score - a.score)
    .slice(0, topK);
}

/* ------------------------------------------------------- */
/* Answer generation: Gemini when a key exists, else       */
/* extractive answer built from the retrieved passages.    */
/* ------------------------------------------------------- */

async function generateWithGemini(question, passages) {
  const apiKey = process.env.GEMINI_API_KEY;
  if (!apiKey) return null;

  const context = passages
    .map((p, i) => `[${i + 1}] (${p.docName}) ${p.text}`)
    .join('\n\n');

  const prompt =
    'You are DocuMind, a cognitive document assistant. Answer the question ' +
    'using ONLY the passages below. If the passages do not contain the ' +
    'answer, say so clearly. Cite passages like [1], [2].\n\n' +
    `Passages:\n${context}\n\nQuestion: ${question}`;

  const res = await fetch(
    'https://generativelanguage.googleapis.com/v1beta/models/' +
      `gemini-2.0-flash:generateContent?key=${apiKey}`,
    {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ contents: [{ parts: [{ text: prompt }] }] }),
    }
  );
  if (!res.ok) throw new Error(`Gemini API error: ${res.status}`);
  const data = await res.json();
  return data?.candidates?.[0]?.content?.parts?.[0]?.text || null;
}

function extractiveAnswer(passages) {
  const lines = passages.map(
    (p, i) => `[${i + 1}] ${p.text} (from ${p.docName})`
  );
  return (
    'Here are the most relevant passages from your documents:\n\n' +
    lines.join('\n\n') +
    '\n\nTip: set GEMINI_API_KEY to get generated, context-aware answers.'
  );
}

/* ------------------------------ */
/* API routes                     */
/* ------------------------------ */

app.get('/api/health', (req, res) => {
  res.json({
    status: 'ok',
    documents: store.documents.length,
    gemini: Boolean(process.env.GEMINI_API_KEY),
  });
});

app.get('/api/documents', (req, res) => {
  res.json(
    store.documents.map(({ id, name, pages, chunks, uploadedAt }) => ({
      id,
      name,
      pages,
      chunkCount: chunks.length,
      uploadedAt,
    }))
  );
});

app.post('/api/documents', upload.single('file'), async (req, res) => {
  try {
    if (!req.file) return res.status(400).json({ error: 'No PDF uploaded.' });
    const parsed = await pdfParse(req.file.buffer);
    const chunks = chunkText(parsed.text);
    if (!chunks.length) {
      return res.status(422).json({ error: 'No readable text found in this PDF.' });
    }
    const doc = {
      id: crypto.randomUUID(),
      name: req.file.originalname,
      pages: parsed.numpages,
      chunks,
      uploadedAt: new Date().toISOString(),
    };
    store.documents.push(doc);
    saveStore();
    res.status(201).json({
      id: doc.id,
      name: doc.name,
      pages: doc.pages,
      chunkCount: chunks.length,
    });
  } catch (err) {
    res.status(500).json({ error: err.message });
  }
});

app.delete('/api/documents/:id', (req, res) => {
  const before = store.documents.length;
  store.documents = store.documents.filter((d) => d.id !== req.params.id);
  if (store.documents.length === before) {
    return res.status(404).json({ error: 'Document not found.' });
  }
  saveStore();
  res.json({ deleted: true });
});

app.post('/api/chat', async (req, res) => {
  try {
    const question = (req.body.question || '').trim();
    if (!question) return res.status(400).json({ error: 'Question is required.' });
    if (!store.documents.length) {
      return res.json({
        answer: 'Please upload a PDF first, then ask me anything about it.',
        sources: [],
      });
    }

    const passages = retrieve(question);
    if (!passages.length) {
      return res.json({
        answer:
          'I could not find anything relevant in your documents for that question. ' +
          'Try rephrasing it with words that appear in the document.',
        sources: [],
      });
    }

    let answer = null;
    let mode = 'extractive';
    try {
      answer = await generateWithGemini(question, passages);
      if (answer) mode = 'gemini';
    } catch {
      answer = null; // fall back to extractive answering
    }
    if (!answer) answer = extractiveAnswer(passages);

    const entry = {
      id: crypto.randomUUID(),
      question,
      answer,
      mode,
      sources: passages.map((p) => ({ document: p.docName, chunk: p.chunkIndex })),
      askedAt: new Date().toISOString(),
    };
    store.chats.push(entry);
    saveStore();
    res.json(entry);
  } catch (err) {
    res.status(500).json({ error: err.message });
  }
});

app.get('/api/chats', (req, res) => {
  res.json(store.chats.slice(-50));
});

app.listen(PORT, () => {
  console.log(`DocuMind AI running at http://localhost:${PORT}`);
});
