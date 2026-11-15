# What to do, step by step

## A. Train the models on Kaggle (about 1.5-2 hours of GPU time in total)
1. Zip this project folder (`clauseguard_project.zip` is already made for you).
2. kaggle.com → **Datasets → New Dataset** → upload the zip → name it `clauseguard`.
3. **Code → New Notebook** → **File → Import Notebook** → upload `kaggle_train.ipynb`.
4. In the notebook: **+ Add Input** → your `clauseguard` dataset.
   Right panel **Session options**: Accelerator = *GPU T4 x2*, Internet = *On*.
5. **Run all** (or run cell by cell). Steps and rough times are written in the notebook.
6. When it finishes, open the **Output** tab and download `trained_models.zip`.
   Copy the numbers printed in step 7 (the evaluation) into your report/slides.

If a session runs out of time, re-run only the missing step, since each cell saves its own model.

## B. Make it better with your own data (important for marks: "realistic", "evidence-based")
1. Collect 30-50 real rental / freelance / job contracts (anonymise names).
2. Run them through the app, export the clauses, and hand-label risk as low / medium / high
   in `data/risk_hand_labeled.csv` (columns: `text,label`). This is your honest TEST set.
   Mixing ~half of it into `data/risk_train.csv` before training the risk head also helps.
3. Put normal clauses from those contracts in `data/own_clauses.csv` (column `text`) and
   train the anomaly model with `--extra data/own_clauses.csv`.
4. Read 50 rows of `data/simplify_train.csv` (teacher output) and delete bad ones; write
   10-20 more pairs in `data/simplify_seed.csv` in your own words.
5. Add more questions to `data/rag_eval.csv` using your own contracts.

## C. Run the whole app on your laptop
    python -m venv venv && venv\Scripts\activate        (Mac/Linux: source venv/bin/activate)
    pip install -r requirements.txt
    unzip trained_models.zip into this folder      (you should now have models/clause_bert etc.)
    # terminal 1 - backend
    uvicorn backend.main:app --port 8000
    # terminal 2 - frontend
    streamlit run app.py
Open http://localhost:8501. The sidebar shows which models were found; anything missing
falls back to keyword rules, so the app never crashes. First run downloads FLAN-T5-base
and MiniLM from Hugging Face (needs internet once).
Run `python -m pytest` to check that everything still works.

## D. What to say in the report (maps to the marking criteria)
- **Novelty/Need:** personal contracts + privacy (no third-party LLM API) + one pipeline.
- **Complexity:** 5 models (DistilBERT x2, autoencoder, FLAN-T5, SBERT/FAISS RAG) + OCR + API.
- **AI incorporation:** table of results from `scripts/evaluate.py` vs each baseline.
- **Be honest about limits:** risk labels are weak labels + hand-labelled test set;
  anomaly and simplification evaluations are small; app gives information, not legal advice.

## Troubleshooting
- `CUDA out of memory`: add `--bs 16` to train_bert.py.
- `lex_glue` download error: make sure Kaggle Internet is On.
- Simplifier gives odd output: you need more/better pairs (section B4), then retrain.
- Slow on CPU: untick "Plain-language explanations" in the sidebar.
