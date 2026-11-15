"""Streamlit frontend.   Run:  streamlit run app.py   (backend must be running)"""
import os
import requests
import streamlit as st

API = os.environ.get("BACKEND_URL", "http://127.0.0.1:8000")
ICON = {"high": "🔴", "medium": "🟠", "low": "🟢"}

st.set_page_config(page_title="ClauseGuard", layout="wide")
st.title("ClauseGuard")
st.caption("Understand a contract before you sign it. General information only, not legal advice.")

with st.sidebar:
    st.header("Upload")
    f = st.file_uploader("Contract (PDF, DOCX, TXT, or a photo)", type=["pdf", "docx", "txt", "png", "jpg", "jpeg"])
    simplify = st.checkbox("Plain-language explanations", value=True)
    go = st.button("Analyse", type="primary", disabled=f is None)
    try:
        h = requests.get(f"{API}/health", timeout=3).json()["models"]
        st.caption("Models: " + ", ".join(f"{k.replace('_', ' ')}: {v}" for k, v in h.items() if k != "errors"))
    except Exception:
        st.error("Backend not reachable. Start it with: uvicorn backend.main:app --port 8000")

if go and f:
    with st.spinner("Reading and analysing the contract..."):
        r = requests.post(f"{API}/analyze", files={"file": (f.name, f.getvalue())},
                          data={"simplify": str(simplify).lower()}, timeout=600)
    if r.ok:
        st.session_state["doc"] = r.json()
        st.session_state.pop("qa", None)
    else:
        st.error(r.json().get("detail", r.text))

doc = st.session_state.get("doc")
if not doc:
    st.info("Upload a contract in the sidebar and press Analyse.")
    st.stop()

tab1, tab2, tab3 = st.tabs(["Clause review", "Ask a question", "Report"])

with tab1:
    s = doc["summary"]
    a, b, c = st.columns(3)
    a.metric("High risk", s["high"]); b.metric("Medium", s["medium"]); c.metric("Low", s["low"])
    show = st.multiselect("Show", ["high", "medium", "low"], default=["high", "medium", "low"])
    for cl in doc["clauses"]:
        if cl["risk"] not in show:
            continue
        flag = "  ⚠ unusual wording" if cl.get("unusual") else ""
        with st.expander(f"{ICON[cl['risk']]} Clause {cl['id']} · {cl['type']} · {cl['risk']} risk{flag}"):
            if cl.get("plain"):
                st.success("In plain words: " + cl["plain"])
            st.write(cl["text"])
            if cl["reasons"]:
                st.caption("Why it was flagged: " + ", ".join(cl["reasons"]))

with tab2:
    q = st.text_input("Ask about this contract", placeholder="Can my landlord raise the rent mid-year?")
    if st.button("Ask") and q:
        with st.spinner("Searching the contract..."):
            r = requests.post(f"{API}/ask", json={"doc_id": doc["doc_id"], "question": q}, timeout=300)
        st.session_state["qa"] = r.json() if r.ok else {"answer": r.text, "sources": []}
    qa = st.session_state.get("qa")
    if qa:
        st.markdown("**Answer**")
        st.write(qa["answer"])
        st.markdown("**Based on these clauses**")
        for src in qa["sources"]:
            with st.expander(f"Clause {src['id']}  (match {src['score']:.2f})"):
                st.write(src["text"])

with tab3:
    st.write("A short PDF with the main risks, key amounts and dates, and obligations.")
    r = requests.get(f"{API}/report/{doc['doc_id']}", timeout=120)
    if r.ok:
        st.download_button("Download report (PDF)", r.content, "clauseguard_report.pdf", "application/pdf")
