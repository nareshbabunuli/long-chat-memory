# long-chat-memory

### ACSKC: SAN + NALU + LFM

Adaptive Context Scoring and Knowledge Consolidation (ACSKC) — an extractive
"paper note" + supersede-table context layer, with arithmetic computed inside
a small classifier (SAN + NALU-style units), tested with a small language
model (LFM3-1.7B via llama.cpp / KleidiAI) on long conversations.

Author: Naresh Babu Nuli. First published from work done 10–17 Dec 2026.

## Headline result (17 Dec 2026)

250-turn conversations, 24 questions per seed (10 at turn 100, 14 at turn 250),
real LFM3-1.7B, 4-way concurrent (`--parallel 4 --cont-batching`), ctx 2048/slot.

| System | Strict | Tolerant |
|---|---|---|
| Baseline, no filter (seed 0) | 58.3% | 87.5% |
| SAN hybrid (5 seeds) | 70.0% | 93.3% |
| **SAN+NALU+LFM, untouched seeds 0,1,3,4** | **100% (96/96)** | **100% (96/96)** |

For an apples-to-apples subset comparison, the SAN hybrid on seeds 0,1,3,4
alone was 70.8% strict / 94.8% tolerant.

Seed 2 was used for tuning (4 iterations, logs included) and also reached
100/100; seeds 0, 1, 3, 4 were run afterwards with the frozen script and no
tuning. Speed: ~290 s answer wall per seed (~12 s/answer throughput with 4
concurrent, ~48 s latency each), ~330 s including SAN+NALU training — about
the same speed as the baseline, with higher accuracy.

Full logs, per-answer JSONL and summaries are in [`logs/`](logs/), including
the baseline 5-seed run and the seed-2 iteration logs (run1–run3) so the
tuning history is visible, not hidden.

## Caveats — read before quoting

- **Not general context rot solved.** Same benchmark, same conversation
  template and question types across seeds; seeds differ in values/conversation,
  not domain. Next proof needs different domains and longer contexts.
- **COPY_EXACTLY:** SAN state + NALU decide the value; the LFM copies/verbalises
  it under a strict one-line format. This measures the integrated system, not
  LFM recall alone.
- SAN classifier is untrained; preference/conflict parsing is rule-based on top
  of SAN labels; NALU numeric slots are pre-parsed (text→slots unsolved).
- NALU/NAU/NMU are prior art (Trask et al. 2018; Madsen & Johansen, ICLR 2020;
  iNALU, Schlör et al. 2020). The contribution here is the combination:
  SAN retention + typed arithmetic units inside the classifier + extractive
  paper note with current/superseded/conflict tables + pre-checks, integrated
  with a small on-device-class model.

## How it works

See [ARCHITECTURE.md](ARCHITECTURE.md). In short, four error classes, four fixes:

1. **Preference recall** — SAN paper note + preference current/original table,
   pre-check injected at both checkpoints.
2. **Arithmetic** — SAN+NALU prototype trained and snapped to exact
   {-1,0,1}/{0,1} weights; totals computed inside the model (~0.002 s,
   0 model tokens), injected as `COPY_EXACTLY`; the LFM must not recompute.
3. **Conflicts** — current / superseded / conflicting quotes tracked separately,
   including tail turns; superseded values excluded from the conflict set.
4. **Formatting** — strict one-line template per question type, `max_tokens=12`,
   check placed after the question. No post-processing of answers.

## Code

- `code/acskc_san_nalu_lfm.py` — integrated runner (frozen logic from the
  17 Dec 2026 run, sha256 `6d173121…e1f04`; only paths/endpoint/seed made
  configurable via environment for this package).
- `code/san.py` — SAN self-attention retention classifier (untrained).
- `code/san_nalu_prototype.py` — SAN + arithmetic-units classifier (102 params,
  pure NumPy, in-file autograd).
- `code/acskc_prototype_v07.py` — canonicalisation/similarity helpers + earlier
  ACSKC prototype (host/key placeholders — set your own).
- `code/evaluation/accuracy.py` — strict/tolerant scoring.
- `code/dataset/` — benchmark conversations, questions, ground truth, generator.

## Run it

Requires Python 3.10+, NumPy, and a llama.cpp `llama-server` serving an
LFM3-1.7B GGUF with 4 slots, e.g.:

```bash
llama-server -m LFM3-1.7B-QAD-Q4_0.gguf --port 18092 \
  --threads 2 --parallel 4 --cont-batching --ctx-size 8192
pip install -r requirements.txt
ACSKC_SEED=0 LFM_BASE_URL=http://127.0.0.1:18092 python3 code/acskc_san_nalu_lfm.py
```

Outputs (log, JSONL, summary JSON) are written to `logs/` (override with
`ACSKC_OUT_DIR`). One seed takes ~5–6 minutes on 2 CPU cores, dominated by
prompt processing.

## Licence

MIT — see [LICENSE](LICENSE).
