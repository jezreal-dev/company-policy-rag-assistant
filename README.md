# Company Policy Q&A Assistant

A small RAG service that answers employee questions from a set of company policy documents, cites where each answer came from, and says so when the documents don't cover the question.

This was built for the Talent Nation AI Engineer practical assessment. The brief provides ten policy documents from a fictional company (Kestrel Nova Ltd), fifteen test questions, and an API contract the service has to follow. Some of the questions can be answered from the documents, some need facts from two different policies, and some can't be answered at all. The assistant has to handle all three cases without guessing.

This is an assessment project, not a production HR tool. The policies are fictional and the evaluation set is small (more on that near the end).

## What it does

You send a question to `POST /ask`. The service finds the most relevant policy sections, passes those sections to an LLM as evidence and asks it to base its answer on the supplied information. Every answer comes back with citations in this shape:

```json
{ "doc_id": "04_business_travel_policy", "section": "4", "quote": "Domestic hotels: maximum **NGN 80,000 per night**." }
```

If the policies don't contain the answer, you get `answered: false`, a short explanation, and an empty citation list. If something breaks on the server side (the model provider is down, the vector store can't be read, the model returns a citation that can't be verified), you get a `500` with an error message. A failure is never reported as a polite refusal.

## How it works

There are two separate stages.

Ingestion runs once, whenever the policies change. It reads the Markdown files in `data/policies/`, splits each one at its numbered `## N.` headings, embeds the sections, and stores them in a local ChromaDB database. The ten documents produce 48 sections, and each section becomes one chunk. The document title and the policy metadata line (version, effective date, owner) are included in the text that gets embedded, so a chunk about "Accommodation" still knows it belongs to the Business Travel Policy.

Serving is the FastAPI app. On startup it opens the existing ChromaDB index. It does not rebuild it. For each question it then:

1. Embeds the question and pulls the 6 closest sections (`top_k=6`) by cosine similarity.
2. Sends those sections and the question to the LLM, asking for a JSON answer with citations.
3. Checks every citation against the sections that were actually retrieved for this request.
4. Returns the answer, or a refusal, or a `500`.

Step 3 is the part I focused on most. The model cites a chunk ID and quotes the supporting text. The backend then confirms the chunk ID was one of the six retrieved, confirms the quote really appears in that chunk (tolerating Markdown symbols and typographic differences like non-breaking hyphens), and replaces the quote with the exact text from the source file. The `doc_id` and `section` in the final response come from stored metadata, not from the model. A citation that fails any of these checks causes the whole response to be rejected.

This catches invented citations and altered quotes. It does not prove the cited text actually supports the claim being made. That still takes a human reading the answer, which is why the evaluation below was audited by hand.

## Choices worth knowing about

The brief left the model and tooling choices open, so here is what I picked and the short reasoning.

**Section-aware splitting.** Every section in the supplied policies is between 79 and 355 characters. Splitting by fixed-size windows would have merged unrelated sections and made it harder to report the right section number in a citation. Splitting on the headings keeps each rule with its exceptions and maps directly to the `section` field the API contract wants. There is a paragraph-based fallback for sections over 1,500 characters, but none of the current documents need it.

**Gemini `gemini-embedding-001` for embeddings.** I used the free tier through the REST API, at 768 dimensions (the model supports up to 3072, and 768 is enough for this corpus). Document and question embeddings use different task types, and all 48 sections can be embedded in a single batch request. Nothing is downloaded locally.

**ChromaDB for storage.** It runs in-process, persists to a folder, and needs no separate server. The code always passes in its own vectors, so Chroma never tries to load an embedding model of its own.

**Groq `openai/gpt-oss-120b` for answers.** Also on a free tier. It supports strict JSON Schema output, which keeps the response shape predictable, and responses in my runs took about a second.

**Plain cosine search, no reranker or hybrid search.** In a check of all 15 questions before any generation was added, the expected section was already in the top two results for every answerable question, including the two that need two policies. Extra retrieval machinery would have added complexity without fixing anything I could measure. This is a statement about this small corpus, not about retrieval in general.

**No similarity cutoff for refusals.** The three unanswerable questions still scored around 0.57 to 0.63 against their closest sections, which isn't far from some of the answerable ones. A fixed threshold would have been a guess. Refusals come from the model being told to answer only from the supplied text, plus the citation checks above.

The HTTP clients for both providers are written directly with `httpx` instead of using vendor SDKs. The full reasoning and the alternatives I looked at are in [docs/engineering-log.md](docs/engineering-log.md).

## Setup

You need Python 3.12 or newer, and two free-tier API keys: one from Google AI Studio (embeddings) and one from Groq (answers). The tests don't need either key.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
cp .env.example .env
```

Open `.env` and fill in the two keys. The other settings have working defaults.

| Variable | What it's for |
|---|---|
| `EMBEDDING_API_KEY` | Google AI Studio key for `gemini-embedding-001` |
| `LLM_API_KEY` | Groq key for `openai/gpt-oss-120b` |
| `RETRIEVAL_TOP_K` | How many sections to retrieve per question (default 6) |
| `CHROMA_DIR` | Where the local index is stored (default `chroma_db`) |
| `LLM_TIMEOUT_SECONDS` | Per-request timeout, kept under the contract's 60 seconds (default 30) |

The embedding and answer providers are configured separately on purpose, so a key for one is never used for the other. `.env` is gitignored. Don't commit it.

The model names, base URLs, embedding dimensions and token limits are all in `.env.example` with comments.

## Build the index

First, check that the documents parse without calling any API:

```bash
python scripts/ingest.py --dry-run
```

You should see 10 files and 48 sections, with nothing skipped. Then build the real index (one Gemini embedding request):

```bash
python scripts/ingest.py
```

If you want to see what retrieval returns for a question before involving the LLM, there's a small inspection tool:

```bash
python scripts/inspect_retrieval.py --question "How much paternity leave do I get?"
python scripts/inspect_retrieval.py --all-official
```

It prints the top six sections with their document, section number, and similarity score.

## Run the API

```bash
uvicorn app.main:app --host 0.0.0.0 --port 8000
```

The service listens on port 8000. To use a different port, change the `--port` value in the command. (`PORT` in `.env.example` documents the default but isn't read by the `uvicorn` command itself.)

If you just want to try the endpoints without any API keys, there's an offline demo mode. It builds a throwaway index in a temp directory using a fake embedder and a scripted fake LLM that only knows a handful of questions, so treat it as a smoke test and nothing more:

```bash
uvicorn app.main:create_offline_fake_app --factory --port 8000
```

## API

### `GET /health`

```bash
curl http://127.0.0.1:8000/health
```

```json
{ "status": "ok" }
```

### `POST /ask`: a straightforward answer

```bash
curl -X POST http://127.0.0.1:8000/ask \
  -H "Content-Type: application/json" \
  -d '{"question": "How much paternity leave do I get?"}'
```

```json
{
  "question": "How much paternity leave do I get?",
  "answered": true,
  "answer": "You are entitled to 10 working days of paternity leave at full pay.",
  "citations": [
    {
      "doc_id": "08_parental_leave_policy",
      "section": "2",
      "quote": "Fathers and partners receive **10 working days** of paternity leave at full pay."
    }
  ]
}
```

### `POST /ask`: an answer that needs two policies

The hotel limit lives in the travel policy and the approval rule lives in the expense policy, so the answer cites both.

```bash
curl -X POST http://127.0.0.1:8000/ask \
  -H "Content-Type: application/json" \
  -d '{"question": "I stayed in a hotel costing NGN 70,000 per night on a domestic work trip. Is that within the limit, and who needs to approve my claim?"}'
```

```json
{
  "question": "I stayed in a hotel costing NGN 70,000 per night on a domestic work trip. Is that within the limit, and who needs to approve my claim?",
  "answered": true,
  "answer": "Yes, the NGN 70,000 per night hotel cost is within the domestic accommodation limit of NGN 80,000 per night. Because the expense is above NGN 50,000, it requires both line manager and Finance approval.",
  "citations": [
    {
      "doc_id": "04_business_travel_policy",
      "section": "4",
      "quote": "Domestic hotels: maximum **NGN 80,000 per night**."
    },
    {
      "doc_id": "05_expense_reimbursement_policy",
      "section": "3",
      "quote": "Items **above NGN 50,000**: line manager **and** Finance approval."
    }
  ]
}
```

### `POST /ask`: a refusal

```bash
curl -X POST http://127.0.0.1:8000/ask \
  -H "Content-Type: application/json" \
  -d '{"question": "Can I bring my dog to the office?"}'
```

```json
{
  "question": "Can I bring my dog to the office?",
  "answered": false,
  "answer": "The policy documents do not contain information about this.",
  "citations": []
}
```

### Errors

A blank question, a missing `question` field, or a question over 1,000 characters returns `422`:

```json
{ "error": "question: question must not be blank" }
```

Provider outages, quota or billing errors (HTTP 402, 403, 429), vector store failures, and model responses that fail citation checks return `500` with the same `{"error": "..."}` shape. The service does not retry, and it does not fall back to a different provider or model.

## Tests and linting

```bash
pytest
ruff check app scripts evaluation tests
```

The suite has 82 tests and runs without network access or API keys. It uses a fake LLM, a deterministic fake embedder, and mocked HTTP responses. It covers the parser, the Gemini and Groq clients (including quota errors and truncated output), citation validation, the service logic, and the API contract.

## Evaluation

The 15 supplied questions are in `evaluation/test_questions.csv`. Talent Nation didn't provide an answer key, so `evaluation/manifest.json` holds one I wrote myself by reading the policies: which section(s) should support each answer, which facts must appear, and which questions should be refused. It's there so the scoring is transparent and open to challenge, not because it's official.

To run the evaluation:

```bash
# No API calls. Uses the fake LLM, so the numbers mean nothing about the real system.
python evaluation/run_evaluation.py --mode offline-fake

# Live run: one Gemini batch request, then 15 Groq requests one at a time.
python evaluation/run_evaluation.py --mode live --delay-seconds 20
```

I used a 20-second delay between requests during the evaluation to manage Groq's 8,000-token-per-minute limit. Actual token usage can vary, so rate limits still apply. The live run writes `results.csv` only if all 15 questions finish. If it stops partway (for example on a 429), it saves a partial trace and leaves `results.csv` alone.

### Final results

| Outcome | Count |
|---|---|
| Correct answers | 12 (Q1 to Q12) |
| Correct refusals | 3 (Q13 pension, Q14 dog, Q15 stock options) |
| Failures | 0 |

Every answer and citation in `results.csv` was checked by hand against the original policy files. All 15 rows are in [results.csv](results.csv).

This was the second live run. The first run had two real problems and one scoring error, all fixed before the second run. In short: the model sometimes returned typographic characters in quotes that my matcher rejected (which broke Q1), my own scorer wrongly marked Q2 as partially correct, and the Q7 answer stated a police-report requirement that only applies to stolen laptops. The first run's CSV is kept as `evaluation/results/run1_baseline_results.csv`. The details are in [docs/engineering-log.md](docs/engineering-log.md).

### How much to read into this

Fifteen questions over ten short, clean documents is a small test. Passing it shows the pipeline works end to end on this brief. It doesn't show the assistant would be accurate on a larger or messier policy set, on questions phrased differently, or on documents that contradict each other. The first run also showed that the model's output can vary in small ways, so a second run could come out differently.

## Known limitations

The citation checks confirm that quotes are real and came from the retrieved sections. They don't confirm the answer is a faithful reading of those quotes, so something like a flipped negation could get through. The parser assumes Markdown files with numbered `##` headings; PDFs, tables, or differently structured documents would need new parsing. Pure vector search worked here, but a larger corpus with codes or exact policy names would probably benefit from adding keyword search. The service is single-turn with no conversation memory, and it doesn't watch for document changes, so you re-run ingestion whenever the policies change.

## Project layout

```text
app/          FastAPI app, config, parsing, embeddings, vector store, retrieval,
              LLM client, citation checks, and the service that ties them together
data/policies/   The ten policy documents
scripts/      ingest.py and inspect_retrieval.py
evaluation/   Questions, answer manifest, scorer, runner, preserved first-run CSV
tests/        Unit and API tests
docs/         engineering-log.md, the development history and decisions
results.csv   Final evaluation output
```

For the full development history, including what went wrong and how it was fixed, see [docs/engineering-log.md](docs/engineering-log.md).
