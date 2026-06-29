"""
Redrob Hackathon — Sandbox Demo App
====================================

Minimal Streamlit app satisfying Section 10.5 of submission_spec.md: a
hosted environment that accepts a small candidate sample (<=100 candidates),
runs the ranking system end-to-end, and produces a ranked CSV — all within
the compute budget (CPU-only, no GPU, no network calls during ranking).

Deploy this on Streamlit Community Cloud (free tier) or HuggingFace Spaces
(Streamlit SDK), pointing at this repo. No secrets/API keys are required
since the ranker makes zero network calls.

Local run:
    pip install streamlit
    streamlit run sandbox/app.py
"""

import json
import sys
from pathlib import Path

import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from rank import score_candidate, build_reasoning  # noqa: E402

st.set_page_config(page_title="Redrob Ranker — Sandbox", layout="wide")
st.title("Redrob Candidate Ranker — Sandbox Demo")
st.caption(
    "Upload a small candidates.jsonl sample (≤100 candidates) to see the "
    "ranker run end-to-end. This mirrors rank.py exactly — same scoring "
    "function, same honeypot heuristics — just wrapped for interactive use."
)

default_sample_path = Path(__file__).resolve().parent.parent / "data" / "sample_candidates.json"

source = st.radio(
    "Candidate source",
    ["Use bundled sample_candidates.json (first 20)", "Upload a .jsonl file"],
)

candidates = []

if source.startswith("Use bundled"):
    if default_sample_path.exists():
        with open(default_sample_path) as f:
            data = json.load(f)
        candidates = data[:20] if isinstance(data, list) else []
    else:
        st.warning("Bundled sample not found at data/sample_candidates.json")
else:
    uploaded = st.file_uploader("candidates.jsonl (or .json array)", type=["jsonl", "json"])
    if uploaded:
        raw = uploaded.read().decode("utf-8")
        try:
            parsed = json.loads(raw)
            candidates = parsed if isinstance(parsed, list) else [parsed]
        except json.JSONDecodeError:
            candidates = [json.loads(line) for line in raw.splitlines() if line.strip()]
        candidates = candidates[:100]

if candidates:
    st.write(f"Loaded **{len(candidates)}** candidates.")
    if st.button("Run ranker", type="primary"):
        rows = []
        for c in candidates:
            score, info = score_candidate(c)
            if info.get("honeypot"):
                rows.append({
                    "candidate_id": c["candidate_id"],
                    "score": 0.0,
                    "reasoning": f"Excluded — honeypot detected ({info['reason']})",
                })
                continue
            reasoning = build_reasoning(c, info)
            rows.append({
                "candidate_id": c["candidate_id"],
                "score": round(score, 4),
                "reasoning": reasoning,
            })
        rows.sort(key=lambda r: (-r["score"], r["candidate_id"]))
        for i, r in enumerate(rows, start=1):
            r["rank"] = i

        st.dataframe(
            [{"rank": r["rank"], "candidate_id": r["candidate_id"],
              "score": r["score"], "reasoning": r["reasoning"]} for r in rows],
            use_container_width=True,
        )
        csv_text = "candidate_id,rank,score,reasoning\n" + "\n".join(
            f'{r["candidate_id"]},{r["rank"]},{r["score"]:.4f},"{r["reasoning"]}"'
            for r in rows
        )
        st.download_button("Download ranked CSV", csv_text, file_name="sandbox_ranking.csv")
else:
    st.info("Load candidates above to run the ranker.")
