# Step-by-step: from this folder to a submitted project

Follow these steps in order. Each step lists what to do and how you know it worked.

## Step 1: Install and get an API key (30 min)

1. Install Python 3.10–3.12 and Git.
2. Create a free API key at https://console.groq.com/keys (or use Gemini/OpenAI; see `.env.example`).
3. In this folder:
   ```bash
   python -m venv .venv
   source .venv/bin/activate            # Windows: .venv\Scripts\activate
   pip install -r requirements.txt
   cp .env.example .env                 # Windows: copy .env.example .env
   ```
4. Open `.env` and set `LLM_API_KEY` and `ADMIN_TOKEN`.
5. Check it worked: `pytest -q` should show **7 passed**.

## Step 2: Build the knowledge base (10 min)

```bash
python -m scripts.build_index
```
This chunks the 7 sample documents, embeds them, and calls the LLM once per chunk to
extract entities and relations. At the end it prints how many entities and relations it found
and the most-connected entities.
Check it worked: you have `data/index/chunks.json`, `vectors.npy` and `graph.json`.

If you get a rate-limit error, just run the command again: finished chunks are cached in `data/cache/`.

## Step 3: Run the app locally (10 min)

Open two terminals (activate the venv in both):
```bash
uvicorn app.api:app --reload --port 8000        # terminal 1
streamlit run frontend/streamlit_app.py         # terminal 2
```
- Open http://localhost:8501, choose an example question and click **Ask**.
- Tick **Compare all three retrieval modes** on a multi-hop question: this is your best demo moment.
- Open http://localhost:8000/docs to see the API (show this in the viva too).

## Step 4: Put it on GitHub early, and commit often

The marks check the commit history, so do **not** upload everything in one commit.
```bash
git init
git add .
git commit -m "Initial project structure and ingestion pipeline"
git branch -M main
git remote add origin https://github.com/<you>/kg-rag-assistant.git
git push -u origin main
```
Then commit after each change you make (tuning a prompt, adding questions, results, README edits).
Check `git status` before every commit: `.env` must **never** appear in it.

## Step 5: Run the evaluation and record the results (1–2 hours)

```bash
python -m eval.run_eval --sleep 1
```
- This prints a table and saves `eval/results/<time>_summary.md` and `_per_question.csv`.
- Copy the numbers into the **Results** table in `README.md`.
- Read the **Failures** list and write 3–5 lines of error analysis, e.g. "graph mode failed on s03 because no entity was linked from the question".

Triple precision (human evaluation):
```bash
python -m eval.triple_quality sample --n 50
# open eval/results/triples_to_label.csv, put 1 or 0 in the 'correct' column for each row
python -m eval.triple_quality score eval/results/triples_to_label.csv
```

**Optional improvement round (good for marks):** change one setting, re-run the evaluation and
compare. Examples: `GRAPH_HOPS=1` vs `2`, `TOP_K=2` vs `4`, or a smaller `EXTRACT_MODEL`.
You can set these in `.env`. This counts as comparing "at least two configurations".

## Step 6: Use your own documents (optional but impressive)

Put 10–30 PDFs on one topic (e.g. your course notes, or arXiv papers on one subject; check
the licences) in a folder, then:
```bash
python -m scripts.build_index --docs my_docs --fresh
```
Write new test questions about your documents in `eval/questions.json` (same format).

## Step 7: Deploy on Hugging Face Spaces (1 hour)

1. Create an account at huggingface.co → **New Space** → SDK: **Docker** → hardware: free CPU.
2. In the Space **Settings → Variables and secrets**, add the **secrets** `LLM_API_KEY` and `ADMIN_TOKEN`
   (and variables `LLM_BASE_URL`, `LLM_MODEL` if you don't use the defaults).
3. Make sure `data/index/` is committed (built in Step 2); the deployed app loads it on startup.
4. Push the repo to the Space:
   ```bash
   git remote add space https://huggingface.co/spaces/<you>/kg-rag-assistant
   git push space main
   ```
   (Hugging Face asks for an access token as the password: create one under Settings → Access Tokens with write permission.)
5. Wait for the build (about 5–10 minutes). Open the Space URL and test 3–4 questions.
6. Put the URL at the top of `README.md`.

Check free-tier limits before relying on them: Spaces sleep when unused, so open the
URL a few minutes before your demo.

## Step 8: Final submission checklist

- [ ] Public URL works (test in a private/incognito window)
- [ ] GitHub repo with many meaningful commits
- [ ] README: results table filled in, your name, AI-assistance disclosure edited to be accurate
- [ ] Architecture diagram (renders in README on GitHub; screenshot it for your report/slides)
- [ ] Short report + slides (problem → architecture → pipeline → evaluation → limitations)
- [ ] 2–3 minute demo video (screen-record: ask a multi-hop question in compare mode, an absent question, the graph explorer, an upload)
- [ ] Read `docs/HOW_IT_WORKS.md` until you can explain every file without looking

## Suggested schedule for one person

| Days | Work |
|---|---|
| 1 | Steps 1–4: run everything locally, push to GitHub |
| 2 | Read `docs/HOW_IT_WORKS.md` with the code open; change one thing yourself (e.g. the prompt) |
| 3 | Step 5: evaluation + error analysis + one improvement round |
| 4 | Step 6 (own documents) or more test questions |
| 5 | Step 7: deploy; README results |
| 6 | Report, slides, demo video; viva practice |
