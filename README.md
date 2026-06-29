# Redrob Hackathon — Intelligent Candidate Discovery & Ranking

Submission for the **India Runs Data & AI Challenge: Intelligent Candidate
Discovery** track. Ranks the top 100 of 100,000 candidates against the
Senior AI Engineer (Founding Team) JD, entirely on CPU, with no network
calls, in well under the 5-minute budget.

## TL;DR

```bash
pip install -r requirements.txt   # no-op for rank.py itself — stdlib only
python rank.py --candidates ./data/candidates.jsonl --out ./submission.csv
python validate_submission.py ./submission.csv
```

Measured on this repo's dev machine: **~25 seconds wall-clock, <50MB peak
RAM**, single CPU core, zero network calls, against the full 100,000-row
file.

## Repo layout

```
.
├── rank.py                      # the entire ranking pipeline (single file, stdlib only)
├── validate_submission.py       # official format validator (copied from hackathon bundle)
├── requirements.txt             # rank.py needs nothing; sandbox/app.py needs streamlit
├── submission_metadata.yaml     # portal metadata mirror (Section 10.3)
├── data/
│   └── sample_candidates.json   # bundled small sample for sandbox / smoke tests
├── sandbox/
│   └── app.py                   # Streamlit demo app for the Section 10.5 sandbox link
└── README.md
```

## Approach

### Why rule-based, not embeddings/LLM re-ranking

The compute envelope (CPU-only, 5 min, no network, 16GB RAM) rules out a
hosted LLM call per candidate outright, and makes naive dense-embedding
inference over 100K profiles (model load + 100K forward passes + index
build, all on CPU) a tight fit once you also need the second pass for
reasoning generation. More importantly, the JD is explicit that the trap
in this dataset is **keyword density** — "the right answer is not the
candidate whose skills section contains the most AI keywords." A
similarity-search system built on embeddings of free-text skill lists would
walk straight into that trap, because keyword-stuffed profiles produce
*high* cosine similarity to an AI-heavy JD by construction.

Instead, `rank.py` encodes the JD's own stated decision rules directly:

1. **Title gate** — non-technical titles (Marketing Manager, HR Manager,
   etc.) score near zero *regardless of listed skills*, matching the JD's
   explicit statement that a perfect skill list on a "Marketing Manager"
   title is not a fit.
2. **Skill trust multiplier** — each skill's contribution is discounted by
   how little it's actually been used (`duration_months`) and endorsed,
   not just by the proficiency label. This directly targets the
   "expert in 10 skills with 0 years used" keyword-stuffing pattern.
3. **JD disqualifier penalties** — pure-research-only careers,
   consulting-only careers (TCS/Infosys/Wipro/etc. with no product company
   experience), LangChain-bandwagon profiles (recent-only AI exposure, no
   pre-LLM ML production signal), and CV/speech/robotics-only backgrounds
   without NLP/IR exposure are all explicitly down-weighted, because the
   JD names these as disqualifiers in plain language.
4. **Behavioral-signal multiplier** — built from the 23 `redrob_signals`
   fields (recency of activity, recruiter response rate, open-to-work flag,
   interview completion rate, profile completeness, verification status).
   Models the JD's own framing: "a perfect-on-paper candidate who hasn't
   logged in for 6 months ... is, for hiring purposes, not actually
   available."
5. **Honeypot exclusion** — candidates with internally inconsistent
   profiles (e.g. multiple skills claimed at "expert" with ~0 months of
   actual use, or a career-history duration that's mathematically
   impossible given the start date) are detected and **excluded entirely**,
   not just down-ranked.

### Scoring formula

```
base = 0.30·title_fit + 0.35·skills_fit + 0.15·experience_fit
     + 0.12·location_fit + 0.08·notice_fit

base *= disqualifier_penalties   # research-only, consulting-only,
                                  # LangChain-bandwagon, CV/speech-only,
                                  # architect-not-coding (multiplicative,
                                  # applied inside score_experience/score_title)

final = base * behavioral_multiplier   # 0.55–1.15x, from redrob_signals

if honeypot_detected: final = 0   # excluded from ranking entirely
```

Every term above is logged into a per-candidate `info` dict, which is the
*same* data used to generate the `reasoning` column — reasoning can't drift
from the rank because it's generated from the rank's own inputs, not a
separate LLM call.

### Pipeline (two streaming passes, constant memory)

1. **Pass 1**: stream `candidates.jsonl` line by line, score each candidate,
   maintain a size-100 min-heap of `(score, candidate_id)`. The full file is
   never held in memory — peak RSS stays in the tens of MB regardless of
   file size.
2. **Pass 2**: re-stream the file once more, hydrating only the ~100
   winning candidate_ids into full records (cheap substring pre-filter
   before paying for `json.loads`), to generate grounded reasoning text.
3. Sort by rounded score descending, tie-break by `candidate_id` ascending
   (matches `validate_submission.py`'s tie-break rule exactly), write CSV.

### Known limitations / what we'd do with more time

- The disqualifier heuristics (consulting-only, research-only, etc.) are
  keyword/structure-based, not learned. A held-out validation set (rather
  than just the JD's prose description) would let us calibrate the penalty
  multipliers instead of hand-picking them.
- Honeypot detection is heuristic and intentionally over-cautious about
  false negatives — we'd rather miss a few honeypots than disqualify the
  whole submission at Stage 3 for a >10% honeypot rate.
- A v2 could add a lightweight, CPU-only TF-IDF/BM25 layer over
  `career_history.description` text as a secondary signal — we deliberately
  did **not** do this for v1 after noticing the dataset's `description`
  fields are sometimes decoupled from the listed `title` (synthetic-data
  noise), which would have hurt more than helped without further
  validation.

## AI tools used

See `submission_metadata.yaml` → `ai_tools_used` / `ai_usage_summary`.
Fill in honestly before submitting — this file currently has placeholder
values that need to reflect what you actually used.

## Before you submit

- [ ] Fill in real team name / contact info / GitHub URL in
      `submission_metadata.yaml` and the portal form.
- [ ] Deploy `sandbox/app.py` to Streamlit Cloud or HF Spaces and put the
      live URL in `submission_metadata.yaml` → `sandbox_link`.
- [ ] Rename the output CSV to your registered team ID
      (e.g. `team_xxx.csv`) before uploading.
- [ ] Re-run `python validate_submission.py <your file>.csv` one more time
      against the final file.
- [ ] Push real, incremental git commits (not a single dump) — Stage 4
      checks git history for genuine iteration.
- [ ] Make sure the JD-derived keyword lists in `rank.py` actually match
      *your* read of the released `job_description.md` if it differs from
      what's encoded here.
