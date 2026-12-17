# Architecture — ACSKC SAN+NALU+LFM

## Problem

Long conversations rot: facts get superseded, preferences get buried,
conflicting quotes accumulate, and small models fail arithmetic and format
under long context. Summarising with the same small model invents details
(measured 17 Dec 2026: LFM summary invented "€80 each way", repeated a stale
hotel price). ACSKC instead keeps an **extractive** note: verbatim kept turns
plus explicit state tables. Nothing in the note is generated, so nothing in
it can be hallucinated.

## Pipeline

```
conversation turns
      │
      ▼
SAN classifier (code/san.py)          self-attention retention layer,
      │                               untrained hash embeddings + rules;
      │                               labels turns new-fact / duplicate /
      │                               contradiction-update / preference
      ▼
Paper note + state tables             verbatim kept turns;
      │                               current vs superseded values;
      │                               conflicting-quote set;
      │                               preference current/original
      ▼
SAN+NALU arithmetic (code/san_nalu_prototype.py)
      │                               typed units inside the classifier:
      │                               NMU hotel×nights, NAU delta/total/
      │                               remaining, DIV ratio; trained on
      │                               synthetic facts, snapped to exact
      │                               {-1,0,1}/{0,1}; 0 model tokens
      ▼
Pre-check injection                   SAN_CHECK / NALU_CHECK lines placed
      │                               AFTER the question, COPY_EXACTLY
      ▼
LFM3-1.7B (llama.cpp, KleidiAI)       strict one-line format, max_tokens=12,
                                      4-way continuous batching;
                                      copies/verbalises, does not recompute
      ▼
strict + tolerant scoring             code/evaluation/accuracy.py,
                                      no answer post-processing
```

## Components

### SAN (Self-Attention retention classifier)
One self-attention layer over deterministic hash-seeded token embeddings
(untrained — semantic retention is not claimed). Canonicalisation
(number-words→digits, currency normalisation, light stemming) from
`acskc_prototype_v07.py` feeds token/trigram Jaccard similarity for
duplicate/contradiction detection. Goal relevance is canonical goal-token
overlap. Earlier ACSKC scoring: S = 0.35G + 0.30H + 0.20C + 0.15N
(goal, connection, contradiction, novelty; confidence Q kept separate).
Audit finding (17 Dec 2026): a goal-disjoint new fact caps at ~0.35, below
the old 0.40 archive threshold by construction — one reason the extractive
note replaced score-gated dropping in this design.

### Paper note + supersede table
At a checkpoint (turn 200 of 250 in the benchmark; snapshots also at 100),
kept turns are stored verbatim. State is explicit:

- **current** value per topic, with the turn it came from;
- **superseded** values, excluded from answers and from conflict sets;
- **conflicts**: genuinely conflicting quotes tracked separately, including
  tail turns after the checkpoint;
- **preferences**: current and original.

The prompt carries the note + recent tail instead of the whole history:
mean L250 prompt ~900 tokens vs ~1,909 for full context in the baseline run.

### SAN+NALU arithmetic classifier
102 parameters, pure NumPy with a tiny in-file reverse-mode autograd
(gradient check max error 3.5e-10). Inputs are pre-parsed numeric slots plus
a bounded (0.1·tanh) frozen SAN sentence vector that cannot override the
computed result. Units: NMU `Π(gᵢxᵢ + 1 − gᵢ)` learns hotel×nights;
NAU units learn delta (hotel−hotel_old), total (flight+hotel×nights),
remaining (budget−total); DIV ratio via exp(log total − log budget).
Class heads read off the computed result (over-budget ∝ −remaining;
update-vs-duplicate ∝ delta²). Sparsity penalty + snap-to-grid deployment
step give exact arithmetic: snapped total MAE €0.0000, 100% exact-to-cent
in-range and at ×5/×20 extrapolation (1,000 test rows each), where an MLP
baseline (901 params) reached €8,855 MAE at ×20. Raw unsnapped weights are
the extrapolation weakness — snap is required. Known NALU training
instability reproduced (gate init 0.5 diverges; init 0.02 + grad clipping
fixes it). Prior art: NALU (Trask et al. 2018), NAU/NMU (Madsen & Johansen,
ICLR 2020), iNALU (Schlör et al. 2020) — not claimed as new.

### LFM integration
LFM3-1.7B QAD-Q4_0 on llama.cpp with KleidiAI CPU kernels, continuous
batching `--parallel 4 --cont-batching`, ctx 8192 (2048/slot), temperature 0.
Checks are injected after the question as the last instruction before the
format line — placement mattered: with the check before the question the LFM
recomputed totals wrongly (seed-2 runs 1–3 in `logs/`); after the question
with `COPY_EXACTLY` it copies. Mean output ~5 tokens.

## Measured results (17 Dec 2026, logs/ in this repo)

- No-filter baseline, seed 0: strict 58.3%, tolerant 87.5% (L250 50/78.6).
- LFM-summarised context: 66.7/91.7 (summary invented details).
- SAN hybrid (extractive note): 5 seeds strict 70.0%, tolerant 93.3%.
- SAN + pandas/NumPy maths, seed 2: 70.8/95.8.
- SAN+NALU+LFM, seed 2 (tuned, 4 iterations): 100/100.
- **SAN+NALU+LFM, untouched seeds 0,1,3,4: 100% strict, 100% tolerant,
  96/96**, vs 70.8/94.8 SAN-hybrid baseline on the same seeds.
  96/96 answers `concurrent=yes`, parallelism 3.99×, ~290 s answer
  wall/seed (~330 s incl. training).

## Limits / next proof

Same benchmark template across seeds (different values, not domains);
COPY_EXACTLY measures the integrated system, not LFM recall; SAN untrained;
preference/conflict parsing rule-based; numeric slots pre-parsed;
multiplication/division positive-only (no iNALU sign path); 250 turns.
Next: different domains, longer contexts, text→slot extraction, trained SAN,
general drop-in API. **Context rot is not generally solved by this result.**
