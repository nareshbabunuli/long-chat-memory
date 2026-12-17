"""
ACSKC v0.1 — Adaptive Context Scoring and Knowledge Consolidation
Model-independent middleware prototype (heuristic, no LLM calls).

Demonstrates the loop from the spec:
  goal -> score turn (goal, relevance, consistency, novelty, confidence)
       -> decide Continue / Remind / Consolidate
       -> extract knowledge items, merge duplicates, keep contradictions
       -> return only consolidated knowledge + recent turns to the model

This is a skeleton to test the architecture, NOT a validated scorer.
Weights follow the uploaded spec §4.1: G 0.35, H 0.30, C 0.20, N 0.15 (sum 1.0).
Confidence Q is kept separate per knowledge item, NOT in the composite score.

v0.3 adds the LFM backend (user request 10 Dec 2026, voice):
  Liquid Foundation Model, LFM3-1.7B QAD-Q4_0, llama-server already
  running on your own llama-server host.
  LFM decides the forgetting gate; heuristic gate is the fallback
  when LFM is unreachable.   LFM test 15:18 GMT: KEEP, 38 tokens, 18.6 tok/s generation.

v0.7 fixes the two FAILs from the 10 Dec 2026 proof checklist (see
ACSKC-proof-checklist-2026-12-10.md):
  T3 duplicate consolidation — canonicalisation before similarity:
  number-words to digits (eighty -> 80), currency normalisation
  (€80 / 80 euros / EUR 80 -> eur80), lowercasing, light stemming.
  Similarity is now token Jaccard on the canonical form, backed by
  character-trigram Jaccard on the sorted canonical tokens.
  T5 long-conversation stability — template-based novelty: numbers/dates
  are stripped to get a turn's template; a repeat template forces novelty
  LOW, so "Note N" filler consolidates into one item instead of scoring
  as novel every time, and the gate archives repeated templates with no
  goal-token overlap (still retrievable from cold archive).
  Optional LFM duplicate-judge for near-misses (similarity 0.30-0.60):
  only fires when LFM is reachable; never overrides the contradiction veto.
  Pure stdlib — no sklearn / sentence-transformers.
"""
from __future__ import annotations
import re, json, math, subprocess
from dataclasses import dataclass, field, asdict
from datetime import datetime, timezone

STOP = set("the a an and or to of in on for with is are was were be been it this that".split())

def tokens(s: str) -> set[str]:
    return {w for w in re.findall(r"[a-z0-9]+", s.lower()) if w not in STOP}

def jaccard(a: set[str], b: set[str]) -> float:
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)

# ---------------------------------------------------------------- v0.7: canonicalisation
# Purpose: make similarity see the FACT, not the wording. "eighty euros",
# "€80" and "EUR 80" must all become the same token (eur80) before any
# overlap is computed. Pure stdlib.
# ----------------------------------------------------------------
_ONES = {"zero": 0, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5,
         "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10,
         "eleven": 11, "twelve": 12, "thirteen": 13, "fourteen": 14,
         "fifteen": 15, "sixteen": 16, "seventeen": 17, "eighteen": 18,
         "nineteen": 19}
_TENS = {"twenty": 20, "thirty": 30, "forty": 40, "fifty": 50,
         "sixty": 60, "seventy": 70, "eighty": 80, "ninety": 90}
_NUM_WORDS = set(_ONES) | set(_TENS) | {"hundred", "thousand", "million"}
HEDGE = set("about around approximately roughly approx just really very".split())

def _parse_number_run(words: list[str]) -> int:
    total, current = 0, 0
    for w in words:
        if w in _ONES:
            current += _ONES[w]
        elif w in _TENS:
            current += _TENS[w]
        elif w == "hundred":
            current = (current or 1) * 100
        elif w == "thousand":
            total += (current or 1) * 1000
            current = 0
        elif w == "million":
            total += (current or 1) * 1000000
            current = 0
    return total + current

def _number_words_to_digits(text: str) -> str:
    """Replace runs of English number words with digits: eighty -> 80,
    one hundred twenty -> 120. Non-number words pass through untouched."""
    chunks = re.findall(r"[a-z]+|[^a-z]+", text)
    out: list[str] = []
    run: list[str] = []
    def flush():
        nonlocal run
        if run:
            out.append(str(_parse_number_run(run)))
            run = []
    for ch in chunks:
        if ch in _NUM_WORDS:
            run.append(ch)
        elif run and (ch.strip() == "" or ch in ("-", "–")):
            continue  # separator inside a number-word run ("one hundred twenty")
        else:
            flush()
            out.append(ch)
    flush()
    return "".join(out)

def _normalise_currency(text: str) -> str:
    """€80 / 80 euros / EUR 80 -> eur80; £ / $ likewise -> gbp / usd."""
    text = re.sub(r"€\s*(\d+(?:\.\d+)?)", r"eur\1", text)
    text = re.sub(r"£\s*(\d+(?:\.\d+)?)", r"gbp\1", text)
    text = re.sub(r"\$\s*(\d+(?:\.\d+)?)", r"usd\1", text)
    text = re.sub(r"\b(?:eur|euros?)\s*(\d+(?:\.\d+)?)", r"eur\1", text)
    text = re.sub(r"\b(?:gbp|pounds?)\s*(\d+(?:\.\d+)?)", r"gbp\1", text)
    text = re.sub(r"\b(?:usd|dollars?)\s*(\d+(?:\.\d+)?)", r"usd\1", text)
    text = re.sub(r"(\d+(?:\.\d+)?)\s*(?:euros?|eur)\b", r"eur\1", text)
    text = re.sub(r"(\d+(?:\.\d+)?)\s*(?:pounds?|gbp)\b", r"gbp\1", text)
    text = re.sub(r"(\d+(?:\.\d+)?)\s*(?:dollars?|usd)\b", r"usd\1", text)
    return text

def canonical_tokens(text: str) -> set[str]:
    """Lowercased, number-words digitised, currency normalised, stopwords
    and hedges dropped, light plural stemming (flights -> flight)."""
    t = _normalise_currency(_number_words_to_digits(text.lower()))
    out: set[str] = set()
    for w in re.findall(r"[a-z0-9]+", t):
        if w in STOP or w in HEDGE:
            continue
        if len(w) > 3 and w.endswith("s") and not w.endswith("ss"):
            w = w[:-1]
        out.add(w)
    return out

def _trigrams(s: str) -> set[str]:
    if not s:
        return set()
    if len(s) < 3:
        return {s}
    return {s[i:i + 3] for i in range(len(s) - 2)}

def canonical_similarity(a: str, b: str) -> float:
    """Similarity on the canonical form: max of token Jaccard and
    character-trigram Jaccard over the sorted canonical tokens.
    Rewordings with the same content words score ~1.0; different facts
    sharing a few words stay low."""
    ta, tb = canonical_tokens(a), canonical_tokens(b)
    jac = jaccard(ta, tb)
    tri = jaccard(_trigrams(" ".join(sorted(ta))), _trigrams(" ".join(sorted(tb))))
    return max(jac, tri)

def template_key(text: str) -> frozenset:
    """A turn's template: its canonical tokens with every numeric /
    currency token stripped. 'The sky was blue today. Note 237' and
    '... Note 438' share one template — the unique number is not novelty."""
    return frozenset(t for t in canonical_tokens(text) if not any(c.isdigit() for c in t))

def amount_tokens(text: str) -> set[str]:
    """Currency amounts in canonical form (eur80, gbp110, usd50). These are
    the numbers whose change means a DIFFERENT fact — a price update must
    never be consolidated away. Bare digits (counts, 'Note N' counters)
    are not amounts."""
    return {t for t in canonical_tokens(text)
            if re.fullmatch(r"(eur|gbp|usd)\d+(?:\.\d+)?", t)}

@dataclass
class KnowledgeItem:
    id: str
    kind: str  # declarative | procedural | mathematical | contextual
    text: str
    source: str
    confidence: float
    timestamp: str
    related: list[str] = field(default_factory=list)
    status: str = "validated"  # validated | contradicted | superseded
    version: int = 1
    # forgetting-gate state (v0.2)
    score_at_ingest: float = 0.0
    uses: int = 0
    last_used_turn: int = 0
    goal_score: float = 0.0
    source_refs: list[str] = field(default_factory=list)  # v0.6: all evidence turns, not just first
    merges: int = 0  # v0.7: how many later turns consolidated into this item

@dataclass
class TurnScore:
    goal: float; relevance: float; consistency: float; novelty: float; confidence: float
    total: float; action: str; reason: str

@dataclass
class ForgetDecision:
    item_id: str; decision: str  # KEEP | MERGE | ARCHIVE | DROP
    reason: str

class ForgettingGate:
    """Separate gate after scoring. Decides what leaves ACTIVE memory.
    DROP = move to cold archive only. Raw turns are never deleted.
    Thresholds are placeholders to calibrate, like the scoring weights."""
    def __init__(self, drop_score=0.40, archive_age_turns=5, min_confidence_keep=0.8):
        # v0.4: drop_score raised 0.35 -> 0.40. Junk items scored exactly 0.35
        # (C=1.0, N=1.0, G=0, H=0), so 0.35 never dropped them.
        self.drop_score = drop_score
        self.archive_age_turns = archive_age_turns
        self.min_confidence_keep = min_confidence_keep

    def decide(self, item: KnowledgeItem, current_turn: int, depended_on: bool,
               goal_overlap: bool = False) -> ForgetDecision:
        age = current_turn - item.last_used_turn
        # Hard vetoes — never DROP:
        if item.status == "contradicted":
            return ForgetDecision(item.id, "KEEP", "contradicted — keep both versions with provenance until resolved")
        if depended_on:
            return ForgetDecision(item.id, "KEEP", "another item depends on it")
        if item.goal_score >= 0.5:
            return ForgetDecision(item.id, "KEEP", "goal-critical")
        if item.confidence >= self.min_confidence_keep and item.uses >= 2:
            return ForgetDecision(item.id, "KEEP", "high confidence and reused")
        # DROP: low score, low confidence, old, never reused
        if item.score_at_ingest < self.drop_score and item.confidence < 0.6 and item.uses == 0 and age >= 3:
            return ForgetDecision(item.id, "DROP", f"low score {item.score_at_ingest:.2f}, low confidence, unused for {age} turns — to cold archive")
        # ARCHIVE: old, unused, AND low-score — never archive goal-relevant items
        if age >= self.archive_age_turns and item.uses == 0 and item.score_at_ingest < 0.40:
            return ForgetDecision(item.id, "ARCHIVE", f"unused for {age} turns, low score {item.score_at_ingest:.2f} — to cold archive, retrievable")
        # v0.7 ARCHIVE: repeated-template filler. The same template arrived
        # 3+ times (merges), it shares no token with the goal, and it scored
        # low at ingest. It is noise that survived only because merging kept
        # bumping its reuse count. Archived, not deleted — retrieve() can
        # still find it. Goal-overlapping items (e.g. flights, which share
        # "milan" with the goal) are never caught by this rule.
        if item.merges >= 3 and not goal_overlap and item.score_at_ingest < 0.40:
            return ForgetDecision(item.id, "ARCHIVE", f"repeated template ({item.merges} merges), no goal tokens, low score {item.score_at_ingest:.2f} — to cold archive, retrievable")
        return ForgetDecision(item.id, "KEEP", "no forget condition met")

class LFMClient:
    """LFM3-1.7B via llama-server on your own host, reached over SSH.
    Server is on 127.0.0.1:18090 on the VM only — not exposed publicly.
    Returns a ForgetDecision, or None if LFM is unreachable / unparsable,
    so the caller falls back to the heuristic ForgettingGate."""
    def __init__(self, host="<your-llama-server-host>", key="~/.ssh/id_ed25519"):
        import os
        self.host = host
        self.key = os.path.expanduser(key)

    def _chat(self, prompt: str, max_tokens: int = 80) -> str | None:
        """One chat-completion call via SSH + curl to the VM's llama-server.
        Returns the reply text, or None if unreachable / unparsable."""
        payload = json.dumps({"messages": [{"role": "user", "content": prompt}],
                              "temperature": 0.1, "max_tokens": max_tokens})
        # v0.5: base64 the payload — earlier single-quote shell embedding broke
        # on newlines / apostrophes in the prompt, so QA calls returned errors.
        import base64
        b64 = base64.b64encode(payload.encode()).decode()
        cmd = ["ssh", "-i", self.key, "-o", "ConnectTimeout=8", "-o", "BatchMode=yes",
               f"ubuntu@{self.host}",
               f"echo {b64} | base64 -d | curl -s -m 60 http://127.0.0.1:18090/v1/chat/completions "
               f"-H 'Content-Type: application/json' -d @-"]
        try:
            out = subprocess.run(cmd, capture_output=True, text=True, timeout=75)
            data = json.loads(out.stdout)
            return data["choices"][0]["message"]["content"].strip()
        except Exception:
            return None

    def same_fact(self, a: str, b: str) -> bool | None:
        """v0.7 duplicate-judge (tie-breaker only). Asked only for near-misses
        (canonical similarity 0.30-0.60) that the heuristic could not settle.
        Returns True/False, or None if LFM is unreachable / unparsable —
        the caller then treats it as 'not the same fact'. Never called on
        contradictions; never overrides the contradiction veto."""
        prompt = (
            "Do these two sentences state the same fact? Same price, place, "
            "month and direction count as the same fact even if worded "
            "differently. Different prices or different places are NOT the same fact. "
            f'Sentence 1: "{a}" Sentence 2: "{b}" '
            'Reply with JSON only, no other text: {"same": true} or {"same": false}.'
        )
        content = self._chat(prompt, max_tokens=40)
        if content is None:
            return None
        try:
            start, end = content.index("{"), content.rindex("}") + 1
            return bool(json.loads(content[start:end]).get("same"))
        except Exception:
            low = content.lower()
            if "true" in low and "false" not in low:
                return True
            if "false" in low and "true" not in low:
                return False
            return None

    def decide(self, item: KnowledgeItem, goal: str) -> ForgetDecision | None:
        # v0.4: forced JSON, explicit DROP rule. Earlier prompt let LFM say
        # KEEP while calling the item irrelevant. JSON + a clear rule fixes that.
        prompt = (
            f"Goal: {goal}. Knowledge item: {item.text} "
            f"(confidence {item.confidence:.2f}, status {item.status}, uses {item.uses}). "
            "A flight price or hotel price IS related to this goal, even if it alone does not complete the trip. "
            "KEEP goal-relevant facts. DROP only an item that is unrelated to the goal AND has no value for it, "
            "for example weather, food, or pen colour. "
            'Reply with JSON only, no other text: {"decision": "KEEP", "reason": "short reason"} '
            "Decision must be one of KEEP, MERGE, ARCHIVE, DROP."
        )
        content = self._chat(prompt, max_tokens=80)
        if content is None:
            return None
        # Parse JSON, fall back to first decision word in the text
        word, reason = "", content
        try:
            start, end = content.index("{"), content.rindex("}") + 1
            parsed = json.loads(content[start:end])
            word = str(parsed.get("decision", "")).upper()
            reason = str(parsed.get("reason", content))
        except Exception:
            for w in ("DROP", "ARCHIVE", "MERGE", "KEEP"):
                if w in content.upper():
                    word = w
                    break
        if word not in ("KEEP", "MERGE", "ARCHIVE", "DROP"):
            return None
        # Hard veto: LFM may not DROP a contradicted item — override to KEEP
        if word == "DROP" and item.status == "contradicted":
            return ForgetDecision(item.id, "KEEP", "LFM said DROP but item is contradicted — veto, keep with provenance")
        return ForgetDecision(item.id, word, f"LFM: {reason}")

class ACSKC:
    def __init__(self, goal: str, weights=(0.35, 0.30, 0.20, 0.15), lfm: LFMClient | None = None):
        self.goal = goal
        self.goal_tokens = canonical_tokens(goal)  # v0.7: canonical goal tokens
        self.weights = weights  # G, H, C, N — spec §4.1, sum to 1.0
        self.knowledge: list[KnowledgeItem] = []
        self.archive: list[dict] = []  # raw turns kept for recovery, not sent to model
        self.cold_archive: list[KnowledgeItem] = []  # DROP/ARCHIVE go here, retrievable
        self.gate = ForgettingGate()
        self.lfm = lfm  # None = heuristic gate only
        self._n = 0
        self.goals: list[str] = [goal]  # v0.6: goal history, for goal-switch tests
        self.previous_goals: list[str] = []
        self._seen_templates: dict[frozenset, int] = {}  # v0.7: template -> times seen
        self.lfm_judge_log: list[dict] = []  # v0.7: every LFM duplicate-judge call

    def switch_goal(self, new_goal: str) -> None:
        """v0.6: explicit goal change. Old goal is kept, not deleted;
        knowledge is NOT wiped. Single active goal at a time — see report."""
        self.previous_goals.append(self.goal)
        self.goal = new_goal
        self.goals.append(new_goal)
        self.goal_tokens = canonical_tokens(new_goal)

    def retrieve(self, query: str, include_archive: bool = True) -> dict | None:
        """v0.6: search active knowledge first, then cold archive, then raw archive.
        Returns the best match with its location, or None. This is what
        v0.5 lacked — items were moved to cold_archive with no way back."""
        q = canonical_tokens(query)
        pools = [("active", self.knowledge)]
        if include_archive:
            pools.append(("cold_archive", self.cold_archive))
        best = None
        for location, pool in pools:
            for k in pool:
                s = canonical_similarity(query, k.text)
                if best is None or s > best[0]:
                    best = (s, location, k)
        if best and best[0] >= 0.10:
            return {"score": round(best[0], 3), "location": best[1],
                    "item": asdict(best[2])}
        if include_archive:
            for rec in self.archive:
                s = canonical_similarity(query, rec["text"])
                if s >= 0.10:
                    return {"score": round(s, 3), "location": "raw_archive", "item": rec}
        return None

    def score(self, text: str, template_repeat: bool = False) -> TurnScore:
        t = canonical_tokens(text)
        g = jaccard(t, self.goal_tokens)
        # relevance: canonical similarity with all consolidated knowledge.
        # Also keep the best-matching item: the CONSOLIDATE decision needs
        # to compare amounts against THAT item, not just a bare score.
        r = 0.0
        best_k = None
        for k in self.knowledge:
            s = canonical_similarity(text, k.text)
            if s > r:
                r, best_k = s, k
        # consistency: 1.0 unless a negation / number clash with a known item.
        # Numbers are read off the canonical form, so €90 vs "ninety" clash.
        c = 1.0
        canon_str = " ".join(sorted(t))
        for k in self.knowledge:
            overlap = canonical_similarity(text, k.text)
            negated = ("not " in text.lower() or "no longer" in text.lower() or "actually" in text.lower())
            # numeric clash on the same topic, e.g. €90 -> €120
            nums_new = set(re.findall(r"\d+", canon_str))
            nums_old = set(re.findall(r"\d+", " ".join(sorted(canonical_tokens(k.text)))))
            num_clash = bool(nums_new and nums_old and nums_new != nums_old)
            if negated and overlap > 0.15 and num_clash:
                c = 0.3
        # novelty: 1 - overlap with knowledge (new = high).
        # v0.7 template rule: a turn whose template was seen before is NOT
        # novel, even if it carries a unique token (e.g. "Note 237").
        # This is what stops repeated filler scoring as new information.
        n = 1.0 - r
        if template_repeat:
            n = min(n, 0.10)
        # confidence: heuristic — longer, specific turns score higher; kept SEPARATE, not in S_t (spec §4.3)
        q = min(1.0, 0.5 + len(t) / 40.0)
        w = self.weights
        total = w[0]*g + w[1]*r + w[2]*c + w[3]*n  # S_t = 0.35G + 0.30H + 0.20C + 0.15N
        # Decision is evidence-based, not just total (per spec §7):
        if c < 0.5:
            action, reason = "RETRIEVE+RESOLVE", "contradiction vs stored knowledge — retrieve evidence, keep both versions"
        elif g < 0.15 and r < 0.15 and len(self.knowledge) >= 2:
            action, reason = "REMIND", "weak goal + weak relevance — check if topic changed intentionally"
        elif r >= 0.60 and (best_k is None or amount_tokens(text) == amount_tokens(best_k.text)):
            # v0.7: CONSOLIDATE is decided by similarity + amount agreement.
            # The v0.6 condition (n < 0.25 AND r > 0.6) was self-defeating:
            # n is 1 - r by construction, so n < 0.25 silently raised the
            # effective threshold to r > 0.75, and rewordings at 0.71-0.75
            # never merged. The real guard against merging different facts
            # is the amounts check: same words but a different price
            # (eur90 vs eur120) is a different fact and must NOT merge.
            action, reason = "CONSOLIDATE", "repeated information — merge, don't accumulate"
        else:
            action, reason = "CONTINUE", "healthy context"
        return TurnScore(g, r, c, n, q, round(total, 3), action, reason)

    def ingest(self, text: str, kind: str = "declarative", source: str = "turn") -> TurnScore:
        self._n += 1
        # v0.7: template bookkeeping — checked BEFORE scoring, recorded after.
        tkey = template_key(text)
        template_repeat = tkey in self._seen_templates
        self._seen_templates[tkey] = self._seen_templates.get(tkey, 0) + 1
        s = self.score(text, template_repeat=template_repeat)
        self.archive.append({"turn": self._n, "text": text, "score": asdict(s)})
        # mark reuse of the best-matching stored item (canonical similarity)
        best = max(self.knowledge, key=lambda k: canonical_similarity(text, k.text), default=None)
        best_sim = canonical_similarity(text, best.text) if best else 0.0
        if best and best_sim > 0.3:
            best.uses += 1
            best.last_used_turn = self._n
        if s.action == "CONSOLIDATE":
            # merge: bump version, append THIS turn as evidence — v0.6 fix:
            # previously the duplicate's source was lost entirely.
            if best:
                best.version += 1
                best.merges += 1
                best.source_refs.append(f"turn-{self._n}")
                best.timestamp = datetime.now(timezone.utc).isoformat()
            return s
        if s.consistency < 0.5:
            # keep contradiction with provenance, don't overwrite.
            # The LFM duplicate-judge is NEVER consulted here: a
            # contradiction must never be merged away.
            item = KnowledgeItem(f"K{self._n}", kind, text, source, s.confidence,
                                 datetime.now(timezone.utc).isoformat(), status="contradicted",
                                 score_at_ingest=s.total, last_used_turn=self._n, goal_score=s.goal,
                                 source_refs=[f"turn-{self._n}"])
            self.knowledge.append(item)
            return s
        # v0.7 near-miss tie-break: heuristic could not settle it
        # (0.30 <= similarity < 0.60) and it is not a contradiction.
        # Ask the LFM duplicate-judge, if one is attached. Unreachable LFM
        # (same_fact returns None) means "not the same fact" — no merge.
        if best and 0.30 <= best_sim < 0.60 and self.lfm is not None:
            same = self.lfm.same_fact(best.text, text)
            self.lfm_judge_log.append({"turn": self._n, "similarity": round(best_sim, 3),
                                       "judge": same, "a": best.text, "b": text})
            if same:
                best.version += 1
                best.merges += 1
                best.source_refs.append(f"turn-{self._n}")
                best.timestamp = datetime.now(timezone.utc).isoformat()
                return TurnScore(s.goal, s.relevance, s.consistency, s.novelty,
                                 s.confidence, s.total, "CONSOLIDATE",
                                 "LFM duplicate-judge: same fact as stored item — merged")
        item = KnowledgeItem(f"K{self._n}", kind, text, source, s.confidence,
                             datetime.now(timezone.utc).isoformat(),
                             score_at_ingest=s.total, last_used_turn=self._n, goal_score=s.goal,
                             source_refs=[f"turn-{self._n}"])
        self.knowledge.append(item)
        return s

    def run_forgetting_gate(self) -> list[ForgetDecision]:
        """LFM decides first when available; heuristic gate is the fallback.
        DROP/ARCHIVE move items to cold_archive — never deleted."""
        decisions: list[ForgetDecision] = []
        depended = {r for k in self.knowledge for r in k.related}
        keep: list[KnowledgeItem] = []
        for item in self.knowledge:
            d = self.lfm.decide(item, self.goal) if self.lfm else None
            if d is None:
                # v0.7: the repeated-template archive rule needs to know
                # whether the item shares any token with the current goal.
                goal_overlap = bool(canonical_tokens(item.text) & self.goal_tokens)
                d = self.gate.decide(item, self._n, item.id in depended,
                                     goal_overlap=goal_overlap)
            # v0.4 hard override: a KEEP from LFM must not save a low-value item.
            # Score < 0.40, goal < 0.10, never reused, not contradicted -> DROP.
            if (d.decision == "KEEP" and item.status != "contradicted"
                    and item.score_at_ingest < 0.40 and item.goal_score < 0.10
                    and item.uses == 0):
                d = ForgetDecision(item.id, "DROP",
                    f"OVERRIDE: LFM said KEEP, but score {item.score_at_ingest:.2f}, goal {item.goal_score:.2f}, uses 0 — dropped to cold archive")
            # Guard the other way: LFM may not DROP a reused or goal-relevant item.
            if (d.decision == "DROP" and item.status != "contradicted"
                    and (item.uses >= 1 or item.goal_score >= 0.15)):
                d = ForgetDecision(item.id, "KEEP",
                    f"VETO: LFM said DROP, but uses {item.uses}, goal {item.goal_score:.2f} — goal-relevant, kept")
            decisions.append(d)
            if d.decision in ("DROP", "ARCHIVE"):
                self.cold_archive.append(item)
            else:
                keep.append(item)
        self.knowledge = keep
        return decisions

    def context_for_model(self, recent_turns: int = 3) -> dict:
        """What actually goes to the LLM: consolidated knowledge + recent raw turns."""
        return {
            "goal": self.goal,
            "knowledge": [asdict(k) for k in self.knowledge],
            "recent_raw_turns": self.archive[-recent_turns:],
            "archived_turns_not_sent": len(self.archive) - min(recent_turns, len(self.archive)),
        }

if __name__ == "__main__":
    # Worked example from spec §4.2: G=0.95, H=0.80, C=1.00, N=0.70 -> 0.8775
    w = (0.35, 0.30, 0.20, 0.15)
    worked = w[0]*0.95 + w[1]*0.80 + w[2]*1.00 + w[3]*0.70
    assert abs(worked - 0.8775) < 1e-9, worked
    print(f"Spec §4.2 worked example: S = {worked:.4f} (expected 0.8775) ✓\n")
    ac = ACSKC("Book a 3-day Milan trip under €600, flights + hotel, in March")
    demo = [
        ("Flights from London to Milan in March are about €80 return on Ryanair.", "declarative"),
        ("Hotel near Centrale is €90 a night, so 2 nights is €180.", "declarative"),
        ("Hotel near Centrale is €90 a night, so 2 nights is €180.", "declarative"),  # duplicate
        ("I also want to learn Italian cooking while I'm there.", "contextual"),  # drift?
        ("Actually the hotel is not €90, it's €120 a night now.", "declarative"),  # contradiction
    ]
    for text, kind in demo:
        s = ac.ingest(text, kind)
        print(f"{s.action:18} total={s.total} G={s.goal:.2f} R={s.relevance:.2f} C={s.consistency:.2f} N={s.novelty:.2f} | {text[:70]}")
        print(f"  -> {s.reason}")
    print("\n--- forgetting gate (LFM) ---")
    ac.lfm = LFMClient()
    for d in ac.run_forgetting_gate():
        print(f"{d.item_id}: {d.decision} — {d.reason}")
    print(f"Active knowledge: {len(ac.knowledge)} | Cold archive: {len(ac.cold_archive)}")
    print("\n--- context sent to model ---")
    print(json.dumps(ac.context_for_model(), indent=2))
    print(f"\nKnowledge items: {len(ac.knowledge)} | Archived raw turns: {len(ac.archive)}")
