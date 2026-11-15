# ClauseGuard

AI contract assistant: clause classification, risk scoring, unusual-clause detection,
plain-language rewriting, document Q&A (RAG), OCR and PDF report. All models are open-source
and run locally, so contracts never leave your machine.

    clauseguard/   extract (+OCR) · segment · rules · models · anomaly · simplify · rag · report · engine
    backend/       FastAPI  (/analyze, /ask, /report/{id}, /health)
    app.py         Streamlit frontend
    scripts/       prepare_data · make_risk_labels · train_baseline · train_bert · train_anomaly ·
                   build_simplification_data · train_simplifier · evaluate
    data/          seed data, sample contract, hand-labelled files
    kaggle_train.ipynb   run-everything training notebook

Start with **KAGGLE_GUIDE.md**.
