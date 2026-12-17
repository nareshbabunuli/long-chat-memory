# SAN + arithmetic-units classifier prototype — 17 Dec 2026

Authorised by Naresh 17 Dec 2026: recreate the self-attention retention
classifier so the model itself performs number operations and classifies
based on the computed result, not only SAN → pandas/NumPy pass-through.

Code: `code/san_nalu_prototype.py` (new file; `san.py`
imported frozen, not modified). Log:
`logs/acskc-san-nalu-2026-12-17.log` (line-buffered,
fsync per line). Pure NumPy — no torch/sklearn on this machine; tiny
reverse-mode autograd in-file, gradient check max error 3.5e-10 vs
finite differences.

## Prior art — not a new invention

- NALU (Trask et al. 2018): arithmetic operators controlled by learned gates.
- NAU/NMU (Madsen & Johansen, ICLR 2020): exact addition/subtraction and
  subset multiplication units, extrapolation beyond trained ranges.
- iNALU (Schlör et al. 2020): sign handling for multiplication/division.

Ours is only the combination: SAN retention encoder + typed arithmetic
units inside the ACSKC classifier, classification read off the computed
result. Do not claim a new model/algorithm invention.

## Architecture (102 parameters)

Inputs: parsed numeric slots [flight, hotel, nights, budget, flight_old,
hotel_old, noise, noise] (euros/100) + frozen SAN sentence vector (32-d,
untrained hash embeddings from san.py; learned projection bounded by
0.1·tanh so it cannot override the computed result).

- NMU: m = Π (gᵢxᵢ + 1 − gᵢ), gates g ∈ [0,1] → learns hotel × nights
- NAU delta: d = Σ wᵢxᵢ, w ∈ [−1,1] → learns hotel − hotel_old
- NAU total: over [x, m] → learns flight + m
- NAU remaining: over [x, m, total] → learns budget − total
- DIV: ratio = exp(log total − log budget)
- Class heads on computed result: over-budget logit ∝ −remaining;
  update-vs-duplicate logit ∝ d² − bias; plus bounded SAN bias.
- Sparsity penalty pushes NAU weights to {−1,0,1}, gates to {0,1}.
- Snap-to-grid deployment step rounds weights/gates to exact values.

Training: 2,000 synthetic trip facts (flight/hotel €50–200, nights 1–5,
budget €300–900), Adam 8,000 epochs full-batch, loss = MSE(total,
remaining, ratio) + BCE(over-budget, update) + sparsity. First attempt
failed (NMU gates init 0.5 → product explosion, total MAE €164 in-range);
fixed with gates init 0.02 + gradient clipping — the known NALU training
instability, reproduced and handled.

Learned exactly: NMU gates [0,1,1,0,0,0,0,0] = hotel×nights;
NAU total [flight=1, …, m=1]; NAU delta [hotel=1, hotel_old=−1];
NAU remaining [budget=1, total=−1, small residuals ≤0.028].

## Results (1,000 test rows each, seed 99)

| Model | Range | Total MAE | Exact to cent | Over-budget acc | Update acc |
|---|---|---|---|---|---|
| SAN+NALU raw | in-range | €0.12 | 4.5% | 99.5% | 100% |
| SAN+NALU raw | ×5 extrapolate | €0.62 | 1.3% | 99.5% | 81.6% |
| SAN+NALU raw | ×20 extrapolate | €2.47 | 0.4% | 99.5% | 80.6% |
| SAN+NALU snapped | in-range | €0.0000 | 100% | 99.7% | 100% |
| SAN+NALU snapped | ×5 / ×20 | €0.0000 | 100% | 100% | 100% |
| MLP baseline (901 params) | in-range | €2.28 | 0.1% | 98.6% | 100% |
| MLP baseline | ×20 extrapolate | €8,855 | 0% | 80.0% | 78.7% |
| pandas/NumPy layer | ×20 | €0.000000 | 100% | — (formula) | — |

Ratio MAE snapped ×20: 0.000004. Forward 280 µs/row (excl. SAN encode),
0 model tokens. pandas/NumPy: 1.1 µs/row, 0 tokens, exact by construction.

Raw (unsnapped) residual weights are the extrapolation weakness: small
non-zero weights on noise/old slots grow with scale and break the
zero-delta (duplicate) detection at ×5/×20. Snap-to-grid removes them
and gives exact arithmetic at any scale tested. In-range snapped
over-budget is 99.7%, not 100%: bounded SAN bias flips rows where
remaining ≈ €0. That is the frozen untrained SAN costing accuracy.

## vs pandas/NumPy layer (the parallel one-seed test)

- pandas/NumPy: exact always, ~250× faster per row, zero training, but
  the formula is hand-written per operation and lives outside the model;
  a new operation type needs new code.
- SAN+NALU: operation selection is learned (gates found hotel×nights
  from data, ignoring noise slots), arithmetic inside the classifier,
  classification from computed result — but needs training, snap step
  for exactness, and only covers operations its units can express.
- Both use 0 tokens. Neither parses numbers from free text yet — that
  extraction layer is the missing piece for real ACSKC turns.

## Limits

- SAN encoder untrained/frozen (as in san.py); semantic retention not
  improved here. Numeric slots are pre-parsed; text→slots unsolved.
- Multiplication/division assume positive values (prices). Negative
  mul/div needs iNALU sign path, not implemented.
- One synthetic task family, one training seed. Not integrated into
  ACSKC/LFM pipeline; shadow prototype only, deletes/archives nothing.
- Training instability is real (first run diverged); gate init and
  gradient clipping were required.

Next steps if authorised: text→slot extraction from real ACSKC turns,
train SAN encoder jointly, multi-seed, then shadow-mode beside the
pandas/NumPy layer on the benchmark conversations.
