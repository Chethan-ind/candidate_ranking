#!/usr/bin/env python3
"""
Redrob Hackathon — Intelligent Candidate Discovery & Ranking Challenge
========================================================================

Rule-based, fully-explainable ranker for the Senior AI Engineer (Founding Team)
JD. Designed to run CPU-only, no network, <5 min, <16GB RAM on the full
100,000-candidate pool.

Why rule-based instead of an embedding model?
----------------------------------------------
1. Compute constraints (CPU-only, 5 min, no network, no GPU) rule out calling
   any hosted LLM per-candidate, and make even local dense-embedding inference
   over 100K profiles a tight budget once you add index build time.
2. The JD is explicit that the trap in this dataset is *keyword density*:
   "the right answer is NOT find candidates whose skills section contains
   the most AI keywords." A bag-of-skills embedding model run naively would
   walk straight into that trap. A transparent, inspectable scoring function
   lets us encode the JD's *stated disqualifiers* directly (pure-research-only,
   consulting-only, LangChain-bandwagon, CV/speech-only, architect-not-coding)
   rather than hoping a black-box model infers them from a JD paragraph.
3. Stage 4 manual review explicitly rewards reasoning that "references
   specific facts" and "connects to JD requirements." A scoring function we
   built feature-by-feature lets every rank carry a reasoning string that is
   *derived from the same features that produced the score* — no separate
   LLM call needed to write reasoning that risks contradicting the rank.

Pipeline
--------
Single streaming pass over candidates.jsonl (100K lines, ~487MB):
  1. Parse one JSON record at a time (constant memory).
  2. Compute five base sub-scores (title fit, skills fit, experience fit,
     location fit, notice-period fit), apply JD-derived disqualifier
     multipliers, then apply a behavioral-signal multiplier from the 23
     redrob_signals fields.
  3. Run honeypot heuristics; honeypots are zeroed and excluded.
  4. Maintain a size-100 min-heap of (score, candidate_id) — O(N log 100)
     memory and time, so the full pool is never held in memory at once.
  5. Re-open the file a second time to fetch full records ONLY for the
     top-100 candidate_ids (cheap: 100 lookups against an index built in
     pass 1), generate reasoning text, and write the CSV.

Usage
-----
    python rank.py --candidates ./candidates.jsonl --out ./submission.csv

Runtime target: well under 5 minutes on a single CPU core for 100K rows.
"""

import argparse
import csv
import heapq
import json
import re
import sys
import time
from datetime import date, datetime

TODAY = date(2026, 6, 27)

# ---------------------------------------------------------------------------
# JD-derived constants
# ---------------------------------------------------------------------------

# "Things you absolutely need" — core skill families for this JD.
CORE_SKILL_GROUPS = {
    "embeddings": [
        "sentence-transformers", "sentence transformers", "openai embeddings",
        "bge", "e5", "embedding", "embeddings", "text embeddings",
    ],
    "vector_retrieval": [
        "pinecone", "weaviate", "qdrant", "milvus", "opensearch",
        "elasticsearch", "faiss", "vector database", "vector search",
        "hybrid search", "hybrid retrieval", "ann search", "bm25",
    ],
    "python": ["python"],
    "ranking_eval": [
        "ndcg", "mrr", "map", "mean average precision", "a/b testing",
        "ab testing", "evaluation framework", "offline evaluation",
        "learning to rank", "ranking evaluation", "online evaluation",
    ],
}

# "Things we'd like you to have but won't reject you for"
NICE_TO_HAVE_SKILLS = [
    "lora", "qlora", "peft", "fine-tuning llms", "fine-tuning", "finetuning",
    "xgboost", "learning to rank", "llmops", "distributed systems",
    "large-scale inference", "model serving", "kubeflow", "ray",
    "recommendation systems", "recommender systems",
]

# Roles that are flatly not a fit regardless of skills listed (JD: "no matter
# how perfect their skill list looks").
NON_TECHNICAL_TITLES = [
    "marketing", "hr manager", "human resources", "sales", "accountant",
    "content writer", "graphic designer", "customer support",
    "business analyst", "operations manager", "project manager",
    "civil engineer", "mechanical engineer", ".net developer",
]

# Strong-fit titles: hands-on AI/ML/IR engineering roles.
STRONG_TITLES = [
    "ai engineer", "ai research engineer", "ai specialist",
    "machine learning engineer", "ml engineer",
    "recommendation systems engineer", "recommender systems engineer",
    "applied scientist", "search engineer", "search relevance engineer",
    "nlp engineer", "information retrieval engineer",
]

# Adjacent technical roles — transferable, but not a direct hit.
ADJACENT_TITLES = [
    "data scientist", "data engineer", "senior data engineer",
    "analytics engineer", "backend engineer", "software engineer",
    "full stack developer", "cloud engineer", "devops engineer",
    "computer vision engineer", "frontend engineer", "mobile developer",
    "java developer", "qa engineer",
]

JUNIOR_MARKERS = ["junior", "intern", "associate"]
LEADERSHIP_DRIFT_MARKERS = ["architect", "engineering manager", "tech lead", "director"]

CONSULTING_FIRMS = [
    "tcs", "infosys", "wipro", "accenture", "cognizant", "capgemini",
]

CV_SPEECH_ROBOTICS_SIGNALS = [
    "computer vision", "speech recognition", "robotics", "cnn", "yolo",
    "opencv", "tts", "asr", "object detection", "image segmentation",
]
NLP_IR_SIGNALS = [
    "nlp", "natural language processing", "information retrieval", "ir",
    "retrieval", "ranking", "search", "rag", "transformers", "llm",
    "bert", "embeddings",
]

PREFERRED_LOCATIONS = ["pune", "noida"]
TIER1_INDIA_LOCATIONS = [
    "hyderabad", "mumbai", "delhi", "gurugram", "gurgaon", "bangalore",
    "bengaluru", "chennai", "ncr",
]

# ---------------------------------------------------------------------------
# Weights (sum of base components = 1.0)
# ---------------------------------------------------------------------------
W_TITLE = 0.30
W_SKILLS = 0.35
W_EXPERIENCE = 0.15
W_LOCATION = 0.12
W_NOTICE = 0.08

TOP_N = 100


def months_between(d1: date, d2: date) -> int:
    return (d2.year - d1.year) * 12 + (d2.month - d1.month)


def parse_date(s):
    if not s:
        return None
    try:
        return date.fromisoformat(s)
    except (ValueError, TypeError):
        return None


def text_has_any(text, terms):
    text = text.lower()
    return any(t in text for t in terms)


# ---------------------------------------------------------------------------
# Honeypot detection
# ---------------------------------------------------------------------------

def detect_honeypot(candidate):
    """Heuristic detection of 'subtly impossible' profiles. Returns
    (is_honeypot: bool, reason: str)."""

    skills = candidate.get("skills", [])

    # Pattern 1: multiple skills claimed at "expert" proficiency with ~0
    # months of actual use ("expert proficiency in 10 skills with 0 years
    # used" per redrob_signals_doc).
    expert_zero = sum(
        1 for s in skills
        if s.get("proficiency") == "expert" and (s.get("duration_months") or 0) <= 2
    )
    if expert_zero >= 2:
        return True, f"{expert_zero} skills listed as 'expert' with ~0 months of use"

    # Pattern 2: a career_history entry whose claimed duration_months is
    # wildly inconsistent with the actual elapsed time between start_date
    # and end_date (or today, if current) — e.g. "8 years at a company
    # founded 3 years ago."
    for ch in candidate.get("career_history", []):
        sd = parse_date(ch.get("start_date"))
        ed = parse_date(ch.get("end_date")) or TODAY
        if sd:
            actual = months_between(sd, ed)
            claimed = ch.get("duration_months") or 0
            if abs(actual - claimed) > 6 and claimed > actual + 6:
                return True, (
                    f"claims {claimed}mo at {ch.get('company')} but start date "
                    f"only allows ~{actual}mo"
                )

    # Pattern 3: education end_year before start_year.
    for ed_ in candidate.get("education", []):
        if ed_.get("end_year", 0) < ed_.get("start_year", 0):
            return True, "education end_year precedes start_year"

    return False, ""


# ---------------------------------------------------------------------------
# Scoring components
# ---------------------------------------------------------------------------

def score_title(profile, career_history):
    title = (profile.get("current_title") or "").lower()

    if text_has_any(title, NON_TECHNICAL_TITLES):
        return 0.03, "non-technical current title"

    if text_has_any(title, JUNIOR_MARKERS):
        return 0.45, "junior-level title"

    if text_has_any(title, STRONG_TITLES):
        base = 1.0
        note = "direct AI/ML engineering title"
    elif text_has_any(title, ADJACENT_TITLES):
        base = 0.55
        note = "adjacent technical title (transferable, not direct hit)"
    else:
        base = 0.30
        note = "title not clearly aligned to AI/ML engineering"

    # Leadership-drift check: senior in title-only roles for a long current
    # stint may not have written production code recently.
    if text_has_any(title, LEADERSHIP_DRIFT_MARKERS):
        cur = next((c for c in career_history if c.get("is_current")), None)
        if cur and (cur.get("duration_months") or 0) > 18:
            base *= 0.8
            note += "; long architect/lead stint, possible coding gap"

    return base, note


def score_skills(skills):
    if not skills:
        return 0.0, [], "no skills listed"

    group_hits = {g: [] for g in CORE_SKILL_GROUPS}
    nice_hits = []

    for s in skills:
        name = (s.get("name") or "").lower()
        prof = s.get("proficiency", "beginner")
        dur = s.get("duration_months") or 0
        endorsed = s.get("endorsements") or 0

        # Trust multiplier: discount claims with very little real usage,
        # reward claims backed by duration + peer endorsement. This is the
        # main lever against keyword-stuffed skill lists.
        prof_weight = {"beginner": 0.25, "intermediate": 0.55, "advanced": 0.85, "expert": 1.0}.get(prof, 0.3)
        trust = min(1.0, (dur / 24.0)) * 0.7 + min(1.0, (endorsed / 10.0)) * 0.3
        trust = max(trust, 0.15)  # never fully zero out a listed skill
        weighted = prof_weight * trust

        for group, terms in CORE_SKILL_GROUPS.items():
            if any(t in name for t in terms):
                group_hits[group].append((s.get("name"), round(weighted, 2)))

        if any(t in name for t in NICE_TO_HAVE_SKILLS):
            nice_hits.append((s.get("name"), round(weighted, 2)))

    # Core score: average of best hit per group, missing groups count as 0.
    group_scores = []
    matched_core = []
    for group, hits in group_hits.items():
        if hits:
            best = max(h[1] for h in hits)
            group_scores.append(best)
            matched_core.append(max(hits, key=lambda h: h[1])[0])
        else:
            group_scores.append(0.0)
    core_score = sum(group_scores) / len(group_scores)

    nice_bonus = min(0.15, 0.04 * len(nice_hits))

    total = min(1.0, core_score * 0.85 + nice_bonus)
    return total, matched_core, f"core skill groups matched: {len(matched_core)}/4"


def score_experience(profile, career_history, skills):
    yoe = profile.get("years_of_experience", 0) or 0

    # Base bell curve centered on 6-8 years (JD: "6-8 years total, of which
    # 4-5 in applied ML/AI" is described as the imagined ideal candidate).
    if 6 <= yoe <= 8:
        base = 1.0
    elif 5 <= yoe < 6 or 8 < yoe <= 9:
        base = 0.85
    elif 3 <= yoe < 5 or 9 < yoe <= 12:
        base = 0.6
    elif yoe < 3:
        base = 0.3
    else:
        base = 0.45

    notes = []
    penalty = 1.0

    industries = [c.get("industry", "") for c in career_history]
    titles_all = [c.get("title", "").lower() for c in career_history]

    # Disqualifier: pure research-only, no production deployment.
    research_only = all(
        "research" in (ind or "").lower() or "academia" in (ind or "").lower()
        for ind in industries
    ) and industries
    if research_only:
        penalty *= 0.15
        notes.append("pure research/academic background, no production deployment signal")

    # Disqualifier: consulting-only career (no product company experience).
    companies = [c.get("company", "").lower() for c in career_history]
    if companies and all(any(cf in comp for cf in CONSULTING_FIRMS) for comp in companies):
        penalty *= 0.2
        notes.append("entire career at consulting firms, no product company experience")

    # Disqualifier: LangChain-bandwagon — recent-only AI exposure with no
    # pre-LLM-era ML production signal.
    skill_names = [(s.get("name") or "").lower() for s in skills]
    has_langchain = any("langchain" in n for n in skill_names)
    pre_llm_ml = any(
        n in skill_names
        for n in ["scikit-learn", "xgboost", "spark mllib", "tensorflow", "pytorch"]
    )
    if has_langchain and not pre_llm_ml and yoe < 2:
        penalty *= 0.35
        notes.append("AI exposure looks LangChain-only / recent, no pre-LLM ML production signal")

    # Disqualifier: CV/speech/robotics-only, no NLP/IR exposure.
    skill_blob = " ".join(skill_names)
    if text_has_any(skill_blob, CV_SPEECH_ROBOTICS_SIGNALS) and not text_has_any(skill_blob, NLP_IR_SIGNALS):
        penalty *= 0.45
        notes.append("CV/speech/robotics background without NLP/IR/retrieval exposure")

    return base * penalty, "; ".join(notes) if notes else "experience profile aligned with JD band"


def score_location(profile, signals):
    loc = (profile.get("location") or "").lower()
    country = (profile.get("country") or "").lower()
    relocate = signals.get("willing_to_relocate", False)

    if country != "india":
        return (0.35 if relocate else 0.08), "outside India" + (", open to relocate" if relocate else ", no visa sponsorship available")

    if any(p in loc for p in PREFERRED_LOCATIONS):
        return 1.0, "based in Pune/Noida (preferred location)"
    if any(t in loc for t in TIER1_INDIA_LOCATIONS):
        return 0.8, "Tier-1 Indian city, JD explicitly welcomes this location"
    return (0.6 if relocate else 0.4), "other India location" + (", willing to relocate" if relocate else "")


def score_notice(signals):
    days = signals.get("notice_period_days", 90)
    if days <= 30:
        return 1.0, f"{days}-day notice (sub-30, no buyout needed)"
    if days <= 60:
        return 0.8, f"{days}-day notice (within buyout range)"
    if days <= 90:
        return 0.55, f"{days}-day notice (longer, bar gets higher per JD)"
    return 0.35, f"{days}-day notice (long)"


def behavioral_multiplier(signals):
    """Combine the 23 redrob_signals into a single 0.55-1.15 multiplier.
    Models 'a perfect-on-paper candidate who isn't actually available.'"""

    last_active = parse_date(signals.get("last_active_date"))
    recency_days = (TODAY - last_active).days if last_active else 999
    recency_score = max(0.0, 1.0 - recency_days / 180.0)  # decays over ~6 months

    open_flag = 1.0 if signals.get("open_to_work_flag") else 0.5
    response = signals.get("recruiter_response_rate", 0.0) or 0.0
    interview_rate = signals.get("interview_completion_rate", 0.0) or 0.0
    completeness = (signals.get("profile_completeness_score", 50) or 50) / 100.0
    offer_acc = signals.get("offer_acceptance_rate", -1)
    offer_term = 0.5 if offer_acc == -1 else max(0.0, offer_acc)

    verified_bonus = 0.02 * sum([
        bool(signals.get("verified_email")),
        bool(signals.get("verified_phone")),
        bool(signals.get("linkedin_connected")),
    ])

    raw = (
        0.30 * recency_score
        + 0.20 * open_flag
        + 0.20 * response
        + 0.10 * interview_rate
        + 0.10 * completeness
        + 0.10 * offer_term
    )
    multiplier = 0.55 + raw * 0.60 + verified_bonus
    return min(1.15, max(0.55, multiplier))


def score_candidate(candidate):
    profile = candidate.get("profile", {})
    career_history = candidate.get("career_history", [])
    skills = candidate.get("skills", [])
    signals = candidate.get("redrob_signals", {})

    is_honeypot, hp_reason = detect_honeypot(candidate)
    if is_honeypot:
        return 0.0, {"honeypot": True, "reason": hp_reason}

    title_s, title_note = score_title(profile, career_history)
    skills_s, matched_core, skills_note = score_skills(skills)
    exp_s, exp_note = score_experience(profile, career_history, skills)
    loc_s, loc_note = score_location(profile, signals)
    notice_s, notice_note = score_notice(signals)

    base = (
        W_TITLE * title_s
        + W_SKILLS * skills_s
        + W_EXPERIENCE * exp_s
        + W_LOCATION * loc_s
        + W_NOTICE * notice_s
    )

    mult = behavioral_multiplier(signals)
    final = max(0.0, min(1.0, base * mult))

    info = {
        "honeypot": False,
        "title_note": title_note,
        "skills_note": skills_note,
        "matched_core": matched_core,
        "exp_note": exp_note,
        "loc_note": loc_note,
        "notice_note": notice_note,
        "behavioral_mult": round(mult, 3),
        "title_s": round(title_s, 3),
        "skills_s": round(skills_s, 3),
        "exp_s": round(exp_s, 3),
        "loc_s": round(loc_s, 3),
        "notice_s": round(notice_s, 3),
    }
    return final, info


# ---------------------------------------------------------------------------
# Reasoning generation (grounded only in fields present on the candidate)
# ---------------------------------------------------------------------------

def build_reasoning(candidate, info):
    profile = candidate["profile"]
    signals = candidate.get("redrob_signals", {})
    yoe = profile.get("years_of_experience")
    title = profile.get("current_title")
    company = profile.get("current_company")
    loc = profile.get("location")

    core_str = ", ".join(info["matched_core"]) if info["matched_core"] else "no core retrieval/ranking skills matched"

    concerns = []
    if info["exp_note"] != "experience profile aligned with JD band":
        concerns.append(info["exp_note"])
    if info["title_s"] < 0.5:
        concerns.append(info["title_note"])
    if signals.get("notice_period_days", 0) > 60:
        concerns.append(f"{signals.get('notice_period_days')}-day notice period")
    if not signals.get("open_to_work_flag"):
        concerns.append("not currently flagged open-to-work")

    pieces = [
        f"{title} with {yoe} yrs experience at {company} ({loc}).",
        f"Core JD skill match: {core_str}.",
    ]
    if concerns:
        pieces.append("Concerns: " + "; ".join(concerns[:2]) + ".")
    else:
        pieces.append("No major red flags against the JD's stated disqualifiers.")

    return " ".join(pieces)


# ---------------------------------------------------------------------------
# Main pipeline
# ---------------------------------------------------------------------------

def run(candidates_path, out_path, top_n=TOP_N):
    t0 = time.time()
    heap = []  # min-heap of (score, candidate_id) — size capped at top_n
    n_processed = 0
    n_honeypots = 0

    with open(candidates_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                candidate = json.loads(line)
            except json.JSONDecodeError:
                continue
            n_processed += 1
            score, info = score_candidate(candidate)
            if info.get("honeypot"):
                n_honeypots += 1
                continue
            cid = candidate["candidate_id"]
            if len(heap) < top_n:
                heapq.heappush(heap, (score, cid))
            elif score > heap[0][0]:
                heapq.heapreplace(heap, (score, cid))

    print(f"[pass 1] processed {n_processed} candidates, "
          f"{n_honeypots} honeypots excluded, "
          f"{time.time() - t0:.1f}s", file=sys.stderr)

    top_ids = {cid for _, cid in heap}
    # Round once, up front, to the precision we actually write to the CSV.
    # Sorting/tie-breaking must happen on this rounded value — otherwise two
    # candidates that print as the same score could still get a candidate_id
    # ordering that looks unsorted to the validator.
    score_by_id = {cid: round(score, 4) for score, cid in heap}

    # Pass 2: re-read file once more to fetch full records for the top-N
    # only, so reasoning can be generated from real profile fields. This
    # second pass is still O(N) but does negligible work per line (a fast
    # candidate_id substring check before paying for json.loads).
    top_records = {}
    with open(candidates_path, "r", encoding="utf-8") as f:
        for line in f:
            if len(top_records) == len(top_ids):
                break
            # Fast pre-filter: candidate_id appears verbatim in raw line.
            if not any(cid in line for cid in top_ids):
                continue
            try:
                candidate = json.loads(line)
            except json.JSONDecodeError:
                continue
            cid = candidate.get("candidate_id")
            if cid in top_ids and cid not in top_records:
                top_records[cid] = candidate

    print(f"[pass 2] hydrated {len(top_records)} top records, "
          f"{time.time() - t0:.1f}s total", file=sys.stderr)

    # Rank assignment: sort by score desc, tie-break by candidate_id asc.
    ranked = sorted(
        top_records.values(),
        key=lambda c: (-score_by_id[c["candidate_id"]], c["candidate_id"]),
    )

    with open(out_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["candidate_id", "rank", "score", "reasoning"])
        prev_score = None
        for rank, candidate in enumerate(ranked, start=1):
            score = score_by_id[candidate["candidate_id"]]
            if prev_score is not None and score > prev_score:
                score = prev_score  # enforce monotonic non-increasing
            prev_score = score
            _, info = score_candidate(candidate)
            reasoning = build_reasoning(candidate, info)
            writer.writerow([
                candidate["candidate_id"], rank, f"{score:.4f}", reasoning,
            ])
            score_by_id[candidate["candidate_id"]] = score  # keep adjusted value in sync

    print(f"[done] wrote {len(ranked)} rows to {out_path}, "
          f"{time.time() - t0:.1f}s total", file=sys.stderr)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidates", required=True, help="Path to candidates.jsonl")
    parser.add_argument("--out", required=True, help="Path to write submission CSV")
    parser.add_argument("--top-n", type=int, default=TOP_N)
    args = parser.parse_args()
    run(args.candidates, args.out, args.top_n)
