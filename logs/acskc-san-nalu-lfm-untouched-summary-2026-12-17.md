# ACSKC SAN+NALU+LFM — untouched seeds 0,1,3,4, 17 Dec 2026

Authorised by Naresh 17 Dec 2026. Frozen script
`logs/acskc_san_nalu_lfm_2026-12-17.py`
(sha256 `6d17312104176bc6c332aab8952e4a3d4f213658c42d67a801788da8eb6e1f04`,
unchanged before/after). Per-seed copies differ in exactly 5 lines: SEED
value + 4 output paths. No tuning on these seeds, no logic/prompt changes.
Real LFM3-1.7B KleidiAI, test port 18092 only, 4 slots, ctx 2048/slot,
24 jobs/seed (L100 n=10, L250 n=14), heartbeat 10s, flush+fsync log,
concurrent=yes/no per answer.

## Result vs 5-seed SAN hybrid baseline (same seeds)

| Seed | SAN+NALU+LFM strict | tolerant | L100 | L250 | Baseline strict | Baseline tolerant | Baseline L250 |
|---|---|---|---|---|---|---|---|
| 0 | **100% (24/24)** | **100%** | 100/100 | 100/100 | 70.8% | 95.8% | 71.4/92.9 |
| 1 | **100% (24/24)** | **100%** | 100/100 | 100/100 | 70.8% | 95.8% | 64.3/100 |
| 3 | **100% (24/24)** | **100%** | 100/100 | 100/100 | 70.8% | 91.7% | 71.4/92.9 |
| 4 | **100% (24/24)** | **100%** | 100/100 | 100/100 | 70.8% | 95.8% | 64.3/100 |
| **4-seed total** | **100% (96/96)** | **100% (96/96)** | 100/100 | 100/100 | 70.8% | 94.8% | — |

With seed 2 (tuned, 100/100) that is 120/120 on this benchmark, but seed 2
was tuned across 4 iterations; seeds 0,1,3,4 here were untouched.

Proof: 96/96 answers concurrent=yes, 0 concurrent=no, max_slots=4,
parallelism 3.99x each seed, 32–33 heartbeats/seed, answer wall
289.6–292.1s/seed (total ~330s incl. SAN + NALU training ~34s).

## Caveats — not general context rot solved
- Same benchmark, same conversation template and question types as seed 2;
  seeds are different conversations/values, not different domains.
- COPY_EXACTLY: SAN state + NALU decide the value, LFM copies/verbalises.
  This measures the integrated system, not LFM recall alone.
- SAN classifier untrained; preference/conflict parsing rule-based;
  NALU numeric slots pre-parsed. 250 turns, ctx 8192/2048 per slot.
- Next proof needs different domains/contexts and longer runs, not more
  seeds of this template.

## Files
- Runner: `logs/acskc_san_nalu_lfm_untouched_2026-12-17.py`
- Per-seed scripts: `acskc_san_nalu_lfm_seed{0,1,3,4}_2026-12-17.py`
- Logs: `acskc-san-nalu-lfm-seed{0,1,3,4}-2026-12-17.log`
- JSONL: `acskc-san-nalu-lfm-seed{0,1,3,4}-2026-12-17.jsonl`
- Summaries: `acskc-san-nalu-lfm-seed{0,1,3,4}-summary-2026-12-17.json`
- Combined: `acskc-san-nalu-lfm-untouched-summary-2026-12-17.json`
- Runner log: `acskc-san-nalu-lfm-untouched-2026-12-17.log`
