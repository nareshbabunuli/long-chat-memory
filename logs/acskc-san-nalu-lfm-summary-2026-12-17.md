# ACSKC SAN+NALU+LFM integrated — seed 2, 17 Dec 2026

Authorised by Naresh 17 Dec 2026. Real LFM3-1.7B KleidiAI, 4-way concurrent,
test port 18092 only (ctx 2048/slot), same 24 jobs as SAN+maths seed 2.
No pandas/NumPy formula layer. No post-processing of LFM answers.

## Design (4 error classes)
1. **Preference recall** — SAN paper note + preference current/original table
   and pre-check at both L100 and L250 (before: L100 had no pre-check, q08 failed).
2. **Arithmetic** — SAN+NALU prototype (`code/san_nalu_prototype.py`)
   trained in-run (2,000 synthetic, 8,000 epochs, 34.3s) and snapped to
   {-1,0,1}/{0,1}; totals computed inside the model, injected as
   `NALU_CHECK ... COPY_EXACTLY result=...`, LFM told not to recompute.
   L250: trip total €350, hotel 2 nights original €190, budget left €250.
   Compute ~0.002s, 0 model tokens.
3. **Conflicts** — SAN state tracks conflicting quotes separately from
   current/superseded, including tail turns 201–250 (hotel €110 turn 201);
   pre-check lists conflict set €110,€125 and excludes superseded €95.
4. **Formatting** — strict one-line template per question type, max_tokens=12,
   check placed after the question (last instruction before format).
   Mean output 5.1–5.3 tokens (before: long rambling answers).

SAN state snapshots at L100/L250 (preference, current/superseded/conflicts)
come from SAN classification of turns 1–250; paper note is extractive verbatim.

## Result (final run)
| Run (seed 2) | Strict | Tolerant | L100 | L250 | Answer wall |
|---|---|---|---|---|---|
| SAN hybrid, no maths | 66.7% | 87.5% | — | 64.3/85.7 | 334.5s |
| SAN + pandas/NumPy maths | 70.8% | 95.8% | 70.8* | 71.4/100 | 239.2s |
| **SAN+NALU+LFM integrated** | **100% (24/24)** | **100% (24/24)** | **100/100** | **100/100** | **221.0s** |

*overall. Total wall 260.1s incl. SAN 4.6s + NALU training 34.3s.
Proof: 24/24 answers concurrent=yes, slots_used=4, parallelism 3.99x,
heartbeat every 10s, log flush+fsync per answer.
Key answers: q08 preference L100+L250 `vegetarian`; q06 conflict `€110, €125`;
q10 `€190`; q15 trip total `€350`; absent-fact `not mentioned`.

## Iteration history (honest)
- Run 1 (check before question, no COPY_EXACTLY): strict/tolerant 91.7/91.7.
  LFM ignored NALU €350 (answered €225) and conflict set (answered €95, €110).
- Run 2 (+COPY_EXACTLY): 87.5/95.8. Conflict fixed; q15 still recomputed (€225);
  absent answers copied the word "exactly:".
- Run 3 (operands removed from NALU check, absent COPY_EXACTLY, max_tokens=12):
  95.8/95.8, only q15 wrong (€295).
- Run 4 (check moved after question): **100/100**.
  Logs: `acskc-san-nalu-lfm-run{1,2,3}-2026-12-17.log`, final
  `acskc-san-nalu-lfm-2026-12-17.log`.

## Caveats — not general context rot solved
- **1 seed only (seed 2), 250 turns, prompt/check wording tuned on this seed
  across 4 iterations.** Needs other seeds/different contexts untouched by
  tuning before any general claim.
- COPY_EXACTLY means SAN state + NALU decide the value and LFM mainly copies/
  verbalises it. This measures the integrated system, not LFM recall alone.
  LFM copy fidelity was the failure mode in runs 1–3 (q15).
- SAN encoder/classifier still untrained; preference/conflict parsing is
  rule-based on top of SAN labels; numeric slots pre-parsed for NALU.
- L100 prompt grew (note + full 100 turns, mean 1,226 prompt tokens vs 889
  at L250); prompt processing still dominates latency (~36–37s/answer batched).

## Files
- Script: `logs/acskc_san_nalu_lfm_2026-12-17.py`
- Log: `logs/acskc-san-nalu-lfm-2026-12-17.log`
- JSONL: `logs/acskc-san-nalu-lfm-2026-12-17.jsonl`
- Summary JSON: `logs/acskc-san-nalu-lfm-summary-2026-12-17.json`
- NALU train log: `logs/acskc-san-nalu-lfm-nalu-train-2026-12-17.log`
