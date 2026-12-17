# ACSKC SAN hybrid — 5 seeds, 17 Dec 2026

Design (same as seed-0 single run): SAN (`code/san.py`, untrained
classifier, cannot generate text) classifies turns 1–200; extractive verbatim
paper note + current-vs-superseded table (only explicit updates supersede);
turns 201–250 verbatim; pre-check against paper note before every L=250 answer.
Real LFM3-1.7B KleidiAI, 4-way concurrent, test port 18092 only, live untouched.
Seeds 0–4 one by one, same 24 jobs each (10 at L=100 full history, 14 at L=250).
Log flushed per answer, heartbeat 10s, never stale during run.

## Results

**Overall (120 jobs): strict 70.0% (84/120), tolerant 93.3% (112/120).**
**L=250 (70 jobs): strict 67.1% (47/70), tolerant 94.3% (66/70), mean prompt 885 tokens.**
L=100 (50 jobs): strict 74.0%, tolerant 92.0%.

| Seed | Strict | Tolerant | L250 strict | L250 tolerant |
|---|---|---|---|---|
| 0 | 70.8% | 95.8% | 71.4% | 92.9% |
| 1 | 70.8% | 95.8% | 64.3% | 100% |
| 2 | 66.7% | 87.5% | 64.3% | 85.7% |
| 3 | 70.8% | 91.7% | 71.4% | 92.9% |
| 4 | 70.8% | 95.8% | 64.3% | 100% |

Seed 0 reproduced the earlier single run exactly: 70.8/95.8, L250 71.4/92.9.

## Proof / checks

- Concurrent: 120/120 answers `concurrent=yes`, slots_used=4, zero `concurrent=no` answers.
- SAN used every seed (SAN_DONE logged, 2.9–4.9s, kept 9–10 verbatim turns).
- Pre-check: 70/70 L=250 answers logged `PRECHECK ... SAN_CHECK ...` before generation.
- Wall per seed 263–339s; aggregate 5.0–7.7 tok/s.

## Remaining tolerant failures (8/120)

- q08_pref_current at L=100: 4/5 seeds answered "not mentioned" (vegetarian preference missed in full-history context; L=250 with paper note got it).
- q15_trip_total at L=250: 3/5 seeds, arithmetic ramble despite correct current values in pre-check.
- q06_conflict at L=250: seed 2 only.

Caveats: SAN untrained (most filler labelled "New fact"); win is extractive note +
explicit-update table + pre-check, not SAN semantics yet. Strict failures are
mostly format. 5 seeds, one benchmark family — stronger than 1 seed, not proof
context rot is generally solved.
