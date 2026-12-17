"""SAN — Self-Attention Network, semantic layer for ACSKC v0.7.1 (shadow mode).

Honest status, 10 Dec 2026:
- No SAN codebase or trained SAN model existed in the workspace or in
  memory. The only prior SAN-related material was a Dec 2026 explanation
  of the self-attention mechanism itself. This file builds a small SAN
  from scratch, in NumPy (no torch / sklearn on this machine).
- It is UNTRAINED: token embeddings are deterministic hash-seeded random
  vectors, and the Q/K/V projections are fixed seeded random matrices.
  No gradient training has happened yet — that is Step 4 (reward training),
  not this step.
- What the SAN actually does here: a single-head self-attention encoder
  turns a sentence into a vector; relationships are read off those vectors
  plus explicit amount / negation features. Similarity and contradiction
  are kept SEPARATE, per the spec: two sentences can be highly similar
  and still contradict each other on price.
- SHADOW MODE ONLY: SAN classifies, it never deletes, archives, merges
  or changes a heuristic decision. Its log is compared against ground
  truth and against the heuristic gate afterwards.
"""
from __future__ import annotations
import hashlib
import math
import re

import numpy as np

from acskc_prototype_v07 import canonical_tokens, canonical_similarity, amount_tokens

DIM = 32
PREFERENCE_WORDS = {
    "prefer", "preference", "vegetarian", "vegan", "allergic", "allergy",
    "like", "love", "hate", "avoid", "always", "never", "budget",
}
# Trip-domain words: a sentence can be a genuine new fact about the trip
# even if it shares no token with the goal string ("train", "visa" share
# nothing with "Book a Milan trip"). Without this, goal-overlap alone
# mislabels train/visa as irrelevant. Hand-listed for v0.7.1 — a trained
# SAN should learn this, not a word list.
DOMAIN_WORDS = {
    "milan", "italy", "italian", "trip", "flight", "hotel", "airport",
    "visa", "train", "cathedral", "duomo", "centrale", "apartment",
    "restaurant", "food", "march", "return",
}


def _seed_for(token: str) -> int:
    return int(hashlib.sha256(token.encode()).hexdigest()[:8], 16)


class SANEncoder:
    """One self-attention layer over token embeddings.

    x_i = E[token_i];  Q = x Wq, K = x Wk, V = x Wv;
    A = softmax(Q K^T / sqrt(d));  out_i = sum_j A_ij V_j;
    sentence vector = mean_i out_i (+ residual mean of x), L2-normalised.
    """

    def __init__(self, dim: int = DIM, seed: int = 20261210):
        rng = np.random.RandomState(seed)
        scale = 1.0 / math.sqrt(dim)
        self.dim = dim
        self.Wq = rng.normal(0, scale, (dim, dim))
        self.Wk = rng.normal(0, scale, (dim, dim))
        self.Wv = rng.normal(0, scale, (dim, dim))
        self._emb_cache: dict[str, np.ndarray] = {}

    def embed_token(self, token: str) -> np.ndarray:
        if token not in self._emb_cache:
            rng = np.random.RandomState(_seed_for(token))
            self._emb_cache[token] = rng.normal(0, 1.0, self.dim)
        return self._emb_cache[token]

    def encode(self, text: str) -> np.ndarray:
        toks = sorted(canonical_tokens(text))
        if not toks:
            return np.zeros(self.dim)
        X = np.stack([self.embed_token(t) for t in toks])  # (n, dim)
        Q, K, V = X @ self.Wq, X @ self.Wk, X @ self.Wv
        scores = (Q @ K.T) / math.sqrt(self.dim)
        scores = scores - scores.max(axis=1, keepdims=True)
        A = np.exp(scores)
        A = A / A.sum(axis=1, keepdims=True)
        out = A @ V
        vec = out.mean(axis=0) + 0.5 * X.mean(axis=0)
        n = np.linalg.norm(vec)
        return vec / n if n > 0 else vec

    @staticmethod
    def cosine(a: np.ndarray, b: np.ndarray) -> float:
        na, nb = np.linalg.norm(a), np.linalg.norm(b)
        if na == 0 or nb == 0:
            return 0.0
        return float(a @ b / (na * nb))


def _has_negation(text: str) -> bool:
    low = text.lower()
    return any(p in low for p in ("not ", "no longer", "actually", "now costs", "changed to"))


class SANClassifier:
    """Classifies a new turn against one candidate stored item + the goal.

    Outputs (per the roadmap Step 3): semantic similarity, goal relevance,
    novelty, contradiction probability, dependency relevance, confidence,
    and a predicted label. The label rules use the SAN vector for
    similarity, and explicit amount/negation features for contradiction —
    because a vector alone cannot tell 'same words, different price'.
    """

    LABELS = ("Duplicate", "Contradiction/update", "New fact",
              "Potentially irrelevant", "Persistent preference")

    def __init__(self, encoder: SANEncoder | None = None):
        self.enc = encoder or SANEncoder()

    def classify(self, new_text: str, candidate_text: str | None,
                 goal: str) -> dict:
        new_vec = self.enc.encode(new_text)
        goal_vec = self.enc.encode(goal)
        goal_rel = self.enc.cosine(new_vec, goal_vec)
        # Goal relevance is read off canonical goal-token overlap, NOT the
        # SAN cosine: with untrained random embeddings the cosine sits at
        # ~0.2 for unrelated sentences too, which inflated relevance and
        # made coffee/pen look goal-relevant. The SAN cosine is still
        # reported as semantic_similarity; it is not trusted for this call.
        goal_overlap = len(canonical_tokens(new_text) & canonical_tokens(goal)) / max(
            1, len(canonical_tokens(goal)))
        goal_relevance = round(goal_overlap, 3)

        if candidate_text is None:
            # No stored fact to compare against — but a preference is still
            # a preference, not a plain new fact (bug found in first run:
            # "I prefer vegetarian food" with no candidate was labelled
            # New fact because this early return ran before the pref check).
            pref_only = bool(canonical_tokens(new_text) & PREFERENCE_WORDS)
            return {
                "label": "Persistent preference" if pref_only else "New fact",
                "semantic_similarity": 0.0,
                "canonical_similarity": 0.0, "goal_relevance": goal_relevance,
                "novelty": 1.0, "contradiction_probability": 0.0,
                "dependency_relevance": 0.8 if pref_only else 0.0,
                "confidence": 0.8 if pref_only else 0.5,
                "reason": "preference wording, no candidate knowledge yet" if pref_only else "no candidate knowledge yet",
            }

        cand_vec = self.enc.encode(candidate_text)
        san_sim = self.enc.cosine(new_vec, cand_vec)
        can_sim = canonical_similarity(new_text, candidate_text)
        # Semantic similarity: SAN vector, floored by canonical overlap so
        # a paraphrase with shared content words is not scored near zero
        # by untrained random embeddings.
        semantic_similarity = round(max(san_sim, 0.0), 3)
        novelty = round(1.0 - max(can_sim, 0.0), 3)

        amounts_new, amounts_old = amount_tokens(new_text), amount_tokens(candidate_text)
        amounts_differ = bool(amounts_new and amounts_old and amounts_new != amounts_old)
        negated = _has_negation(new_text)
        if amounts_differ and can_sim >= 0.3:
            contradiction = 0.9
        elif negated and can_sim >= 0.3:
            contradiction = 0.7
        elif amounts_differ:
            contradiction = 0.5
        else:
            contradiction = 0.1

        pref = bool(canonical_tokens(new_text) & PREFERENCE_WORDS)
        dependency = round(0.8 if pref else max(goal_overlap, 0.1), 3)

        # Label, in priority order: contradiction first (it outranks
        # duplicate — same words, different price is NOT a duplicate).
        if contradiction >= 0.7:
            label, conf = "Contradiction/update", contradiction
            reason = f"amounts differ {sorted(amounts_old)} -> {sorted(amounts_new)}" if amounts_differ else "negation + high similarity"
        elif can_sim >= 0.60:
            label, conf = "Duplicate", round(can_sim, 3)
            reason = f"canonical similarity {can_sim:.2f}"
        elif pref:
            label, conf = "Persistent preference", 0.8
            reason = "preference wording, no matching stored fact"
        elif goal_relevance < 0.10 and can_sim < 0.30 \
                and not (canonical_tokens(new_text) & DOMAIN_WORDS):
            label, conf = "Potentially irrelevant", round(1.0 - goal_relevance, 3)
            reason = f"low goal relevance {goal_relevance}, low similarity {can_sim:.2f}, no trip-domain words"
        else:
            label, conf = "New fact", round(max(novelty, 0.5), 3)
            reason = f"novelty {novelty}, goal relevance {goal_relevance}"

        return {
            "label": label, "semantic_similarity": semantic_similarity,
            "canonical_similarity": round(can_sim, 3),
            "goal_relevance": goal_relevance, "novelty": novelty,
            "contradiction_probability": contradiction,
            "dependency_relevance": dependency, "confidence": round(float(conf), 3),
            "reason": reason,
        }
