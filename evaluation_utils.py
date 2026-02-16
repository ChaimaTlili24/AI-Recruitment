import re
import numpy as np
from difflib import SequenceMatcher
from sentence_transformers import CrossEncoder

# Load once globally
_model = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")

def _clean(text: str):
    text = text.lower().strip()
    text = re.sub(r"[^a-z0-9\s]", "", text)
    return text

def _has_negation(text: str) -> bool:
    neg_words = ["not", "no", "never", "none", "nothing", "nobody", "without", "neither", "nor"]
    return any(word in text.lower().split() for word in neg_words)

def evaluate_answer(question: str, candidate_answer: str, reference_answer: str) -> float:
    if not candidate_answer or not reference_answer:
        return 0.0

    cand_clean = _clean(candidate_answer)
    ref_clean = _clean(reference_answer)

    # Lexical similarity
    lex_sim = SequenceMatcher(None, cand_clean, ref_clean).ratio()

    # Semantic similarity (sigmoid normalization)
    sem_sim = float(_model.predict([(candidate_answer, reference_answer)])[0])
    sem_sim = 1 / (1 + np.exp(-sem_sim))

    # Negation penalty
    neg_penalty = 0.15 if _has_negation(candidate_answer) != _has_negation(reference_answer) else 0.0

    # Weighted final score
    final_score = 0.85 * sem_sim + 0.15 * lex_sim
    final_score = max(0.0, min(1.0, final_score - neg_penalty))

    return round(float(final_score), 3)

def evaluate_interview(questions, candidate_answers, reference_answers):
    """Return list of dicts [{q,a,ref,score}, ...]"""
    results = []
    for q, a, ref in zip(questions, candidate_answers, reference_answers):
        score = evaluate_answer(q, a, ref)
        results.append({
            "question": q,
            "candidate_answer": a,
            "reference_answer": ref,
            "score": score
        })
    avg = round(np.mean([r["score"] for r in results]), 3) if results else 0
    return {"average_score": avg, "results": results}
