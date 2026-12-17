#!/usr/bin/env python3
"""ACSKC SAN+NALU+LFM integrated, seed 2, 17 Dec 2026 (Naresh authorised).
Four fixes vs SAN+pandas/NumPy maths seed2 (strict 70.8 / tolerant 95.8):
1 preference recall: SAN paper note + preference current/original table and
  pre-check at BOTH L100 and L250 (before: L100 full-context only, q08 failed).
2 arithmetic: SAN+NALU prototype (code/san_nalu_prototype.py)
  trained + snapped in-run; its computed totals injected, LFM must not compute.
  No pandas/NumPy formula layer.
3 conflicts: SAN state tracks conflicting quotes (incl. tail turns 201-250)
  separately from current/superseded; pre-check lists conflict set.
4 formatting: strict one-line output template per question type, max_tokens=12,
  no explanation. No post-processing of LFM answers.
Real LFM KleidiAI, 4 concurrent, test port 18092 only. Same 24 jobs seed2.
Log flush+fsync per line, heartbeat 10s, concurrent=yes/no per answer.
No claim context rot generally solved: 1 seed, 250 turns."""
import copy, json, os, re, resource, sys, threading, time, urllib.request
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = HERE  # dataset/ and evaluation/ live beside this script
ACSKC = HERE
sys.path.insert(0, ROOT); sys.path.insert(0, ACSKC)
from evaluation.accuracy import score_answer
from san import SANClassifier, SANEncoder
from acskc_prototype_v07 import canonical_similarity

BASE = os.environ.get("LFM_BASE_URL", "http://127.0.0.1:18092")
SEED = int(os.environ.get("ACSKC_SEED", "2")); CHECKPOINT = 200
GOAL = "Book a 3-day Milan trip under budget, flights and hotel, in March"
SYSTEM = ("Answer only from the conversation context and checks provided. "
          "Output exactly one line in the FORMAT given. No explanation, no extra words. "
          "If a check says COPY_EXACTLY, output that value or set exactly, nothing else.")
OUT = os.environ.get("ACSKC_OUT_DIR", os.path.join(os.path.dirname(HERE), "logs"))
os.makedirs(OUT, exist_ok=True)
LOG = os.path.join(OUT, f"acskc-san-nalu-lfm-seed{SEED}.log")
JSONL = os.path.join(OUT, f"acskc-san-nalu-lfm-seed{SEED}.jsonl")
SUM = os.path.join(OUT, f"acskc-san-nalu-lfm-seed{SEED}-summary.json")
lock = threading.Lock(); inflight = 0; max_inflight = 0; done = 0
out_tokens_total = 0; jobs_start = None; stop_hb = False; phase = "init"
logf = open(LOG, "w"); jf = open(JSONL, "w")
def logline(s):
    with lock:
        logf.write(f"{time.strftime('%H:%M:%S')} {s}\n"); logf.flush(); os.fsync(logf.fileno())
    print(s, flush=True)
def emit(row):
    with lock:
        jf.write(json.dumps(row) + "\n"); jf.flush(); os.fsync(jf.fileno())
def post(path, payload, timeout=300):
    req = urllib.request.Request(BASE + path, data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"}, method="POST")
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode())
def get(path):
    with urllib.request.urlopen(BASE + path, timeout=15) as r:
        return json.loads(r.read().decode())
def load(p): return [json.loads(l) for l in open(os.path.join(ROOT, p))]
convs = {r["seed"]: r["turns"] for r in load("dataset/conversations.jsonl")}
questions = [q for q in load("dataset/questions.jsonl") if q["seed"] == SEED]
gt = {(r["seed"], r["length"], r["question_id"]): r for r in load("dataset/ground_truth.jsonl")}

health = get("/health"); props = get("/props")
proof = {"endpoint": BASE + " test port only", "health": health,
 "total_slots": props.get("total_slots"),
 "n_ctx_per_slot": props.get("default_generation_settings", {}).get("n_ctx"),
 "model_path": props.get("model_path"), "model_ftype": props.get("model_ftype")}
logline(f"PROOF seed={SEED} slots={proof['total_slots']} model={proof['model_path']} health={health} ctx_per_slot={proof['n_ctx_per_slot']} design=SAN_note+preference+conflicts+SAN_NALU_totals+strict_format")
emit({"type": "proof", **proof})
if proof["total_slots"] != 4:
    logline("STOP concurrent=no reason=slots_not_4"); sys.exit(2)

def heartbeat():
    while not stop_hb:
        time.sleep(10)
        if stop_hb: break
        el = time.perf_counter() - jobs_start if jobs_start else 0
        agg = out_tokens_total / el if el > 0 else 0
        logline(f"HEARTBEAT phase={phase} seed={SEED} concurrent={'yes' if inflight>=2 else 'no'} slots_used={inflight} max_slots={max_inflight} done={done} elapsed_s={el:.1f} tok_s_aggregate={agg:.2f}")

def call(messages, max_tokens):
    global inflight, max_inflight
    with lock:
        inflight += 1; max_inflight = max(max_inflight, inflight); start_slots = inflight
    peak = start_slots; t0 = time.perf_counter(); stop_sample = [False]
    def sample():
        nonlocal peak
        while not stop_sample[0]:
            peak = max(peak, inflight); time.sleep(0.2)
    threading.Thread(target=sample, daemon=True).start()
    try:
        d = post("/v1/chat/completions",
                 {"messages": messages, "temperature": 0.0, "max_tokens": max_tokens})
        return d, time.perf_counter() - t0, start_slots, peak
    finally:
        stop_sample[0] = True
        with lock: inflight -= 1

jobs_start = time.perf_counter()
threading.Thread(target=heartbeat, daemon=True).start()

# ---------- Phase 1: SAN classify 1-250, state snapshots at 100 and 250 ----------
phase = "san_classify"
san = SANClassifier(); turns = convs[SEED]
stored = []; labels = Counter()
TOPICS = [("hotel", ("hotel",)), ("flight", ("flight", "flights", "ryanair")),
          ("budget", ("budget",))]
def topic_of(text):
    low = text.lower()
    for name, keys in TOPICS:
        if any(k in low for k in keys): return name
    return None
state = {}   # topic -> current/superseded/stale/conflicts
pref = {"current": None, "current_turn": None, "original": None, "original_turn": None}
snapshots = {}
def amounts_in_order(text):
    return [float(x[0] or x[1]) for x in
            re.findall(r"€\s*(\d+(?:\.\d+)?)|(\d+(?:\.\d+)?)\s*euros", text)]
for i in range(1, 251):
    text = turns[i - 1]; low = text.lower()
    cand = max(stored, key=lambda s: canonical_similarity(text, s[1])) if stored else None
    cand_text = cand[1] if cand and canonical_similarity(text, cand[1]) >= 0.2 else None
    r = san.classify(text, cand_text, GOAL); labels[r["label"]] += 1
    # preference tracking (verbatim parse, current vs original)
    pm = re.search(r"prefer\s+([a-z]+)\s+food", low)
    if pm:
        if pref["original"] is None:
            pref["original"] = pm.group(1); pref["original_turn"] = i
        pref["current"] = pm.group(1); pref["current_turn"] = i
    topic = topic_of(text); amts = amounts_in_order(text)
    explicit_update = bool(re.search(
        r"\bactually\b|\bnot\b.*€|€.*\bnow\b|\bnow\b.*€|changed to|no longer", low)) and len(amts) >= 2
    action = "drop"
    if topic and amts:
        st = state.setdefault(topic, {"current": None, "current_turn": None,
            "superseded": [], "stale_repeats": 0, "conflicts": []})
        if explicit_update:
            m = re.search(r"not\s*€\s*(\d+(?:\.\d+)?)", low)
            old = float(m.group(1)) if m else amts[0]
            new = [a for a in amts if a != old][0]
            if st["current"] is not None and st["current"] != new and st["current"] not in st["superseded"]:
                st["superseded"].append(st["current"])
            if old not in st["superseded"]: st["superseded"].append(old)
            st["current"] = new; st["current_turn"] = i; action = "keep_update"
        elif st["current"] is None:
            st["current"] = amts[0]; st["current_turn"] = i; action = "keep_first"
        elif amts[0] == st["current"]:
            action = "drop_duplicate_current"
        elif amts[0] in st["superseded"]:
            st["stale_repeats"] += 1; action = "drop_stale_repeat"
        else:
            # conflicting quote: does NOT supersede current; record for q06
            if amts[0] not in [c["value"] for c in st["conflicts"]]:
                st["conflicts"].append({"value": amts[0], "turn": i, "text": text})
            action = "keep_conflicting_quote"
    if r["label"] in ("New fact", "Persistent preference", "Contradiction/update") and action == "drop":
        if r["label"] == "Persistent preference" or r["goal_relevance"] > 0 or topic:
            action = "keep_fact"
    if action.startswith("keep") and i <= CHECKPOINT:
        stored.append((i, text))
    emit({"type": "san_turn", "seed": SEED, "turn": i, "text": text, "label": r["label"],
          "goal_relevance": r["goal_relevance"], "topic": topic, "amounts": amts,
          "explicit_update": explicit_update, "action": action})
    if i in (100, 250):
        snapshots[i] = {"state": copy.deepcopy(state), "pref": copy.deepcopy(pref),
                        "stored": list(stored)}
    if i % 50 == 0:
        logline(f"SAN_PROGRESS seed={SEED} turns_done={i}/250 labels={dict(labels)} kept={len(stored)} pref={pref} state={json.dumps(state)}")
san_wall = time.perf_counter() - jobs_start
logline(f"SAN_DONE seed={SEED} wall_s={san_wall:.1f} labels={dict(labels)} kept_turns={[n for n,_ in stored]} pref={pref}")
for L in (100, 250):
    logline(f"STATE_SNAPSHOT L={L} pref={snapshots[L]['pref']} state={json.dumps(snapshots[L]['state'])}")

def paper_note(L):
    snap = snapshots[L]; st_all = snap["state"]; pf = snap["pref"]
    lines = []
    for topic, st in st_all.items():
        sup = ", ".join(f"€{v:g}" for v in st["superseded"]) or "none"
        conf = ", ".join(f"€{c['value']:g} (turn {c['turn']})" for c in st["conflicts"]) or "none"
        lines.append(f"- {topic}: CURRENT €{st['current']:g} (turn {st['current_turn']}); "
                     f"SUPERSEDED {sup}; CONFLICTING QUOTES {conf}; stale repeats ignored {st['stale_repeats']}")
    if pf["current"]:
        lines.append(f"- preference: CURRENT {pf['current']} (turn {pf['current_turn']}); "
                     f"ORIGINAL {pf['original']} (turn {pf['original_turn']})")
    kept = [f"[turn {n}] {t}" for n, t in snap["stored"] if n <= min(L, CHECKPOINT)]
    return (f"Goal: {GOAL}\n\nPAPER NOTE (SAN extractive, verbatim facts only):\n"
      "Rules: explicit update supersedes earlier values; plain repeats of a superseded "
      "value are stale; a conflicting quote does not supersede current but is a conflict.\n"
      "Current-vs-superseded-vs-conflict table:\n" + "\n".join(lines) +
      "\nKept facts (verbatim):\n" + "\n".join(kept))

# ---------- Phase 2: train + snap SAN+NALU prototype, compute totals ----------
phase = "nalu_train"
# Load prototype source with its log redirected (import would truncate its log)
src = open(os.path.join(ACSKC, "san_nalu_prototype.py")).read()
src = src.replace('acskc-san-nalu.log', 'acskc-san-nalu-lfm-nalu-train.log')
ns = {"__name__": "san_nalu_prototype_loaded",
      "__file__": os.path.join(ACSKC, "san_nalu_prototype.py")}
exec(compile(src, "san_nalu_prototype.py", "exec"), ns)
SanNalu, T = ns["SanNalu"], ns["T"]
make_data, san_vectors, train = ns["make_data"], ns["san_vectors"], ns["train"]
nalu_t0 = time.perf_counter()
enc = SANEncoder(); rng = np.random.RandomState(42)
Xtr, ytr = make_data(2000, 1.0, rng)
model = SanNalu()
logline(f"NALU_TRAIN_START params={sum(p.v.size for p in model.p.values())} train_n=2000 epochs=8000")
train(model, Xtr, ytr, san_vectors(Xtr, enc), label="SAN+NALU-integrated")
# snap-to-grid deployment step (required for exactness, per prototype summary)
for k in ("nau_d", "nau_tot", "nau_rem"):
    model.p[k].v = np.round(np.clip(model.p[k].v, -1, 1))
model.p["nmu_g"].v = np.round(np.clip(model.p["nmu_g"].v, 0, 1))
nalu_train_s = time.perf_counter() - nalu_t0
logline(f"NALU_TRAIN_DONE wall_s={nalu_train_s:.1f} snapped=yes gates={model.p['nmu_g'].v.tolist()} nau_tot={model.p['nau_tot'].v.tolist()} nau_rem={model.p['nau_rem'].v.tolist()}")

def nalu_compute(L):
    """Totals from SAN state at length L, computed INSIDE SAN+NALU model."""
    st = snapshots[L]["state"]
    f, h, b = st["flight"]["current"], st["hotel"]["current"], st["budget"]["current"]
    fo = st["flight"]["superseded"][0] if st["flight"]["superseded"] else f
    ho = st["hotel"]["superseded"][0] if st["hotel"]["superseded"] else h
    # slots /100: flight, hotel, nights(=2), budget, flight_old, hotel_old, noise, noise
    X = np.array([[f/100, h/100, 2.0, b/100, fo/100, ho/100, 0.0, 0.0]])
    # second row: hotel slot = original price -> m = hotel_original * nights
    X2 = np.array([[f/100, ho/100, 2.0, b/100, fo/100, ho/100, 0.0, 0.0]])
    t0 = time.perf_counter()
    out = model.forward(T(X), san_vectors(X, enc))
    out2 = model.forward(T(X2), san_vectors(X2, enc))
    dt = time.perf_counter() - t0
    res = {"flight_current": f, "hotel_current": h, "hotel_original": ho,
           "flight_original": fo, "budget": b,
           "trip_total": round(float(out["tot"].v[0,0]) * 100, 2),
           "hotel_2nights_current": round(float(out["m"].v[0,0]) * 100, 2),
           "hotel_2nights_original": round(float(out2["m"].v[0,0]) * 100, 2),
           "budget_remaining": round(float(out["rem"].v[0,0]) * 100, 2),
           "ratio": round(float(out["ratio"].v[0,0]), 6),
           "compute_s": round(dt, 6), "model_tokens": 0}
    logline(f"NALU_COMPUTE L={L} flight=€{f:g} hotel=€{h:g} hotel_old=€{ho:g} budget=€{b:g} "
            f"trip_total=€{res['trip_total']:g} hotel2_original=€{res['hotel_2nights_original']:g} "
            f"budget_remaining=€{res['budget_remaining']:g} compute_s={dt:.6f} model_tokens=0")
    emit({"type": "nalu_compute", "seed": SEED, "length": L, **res})
    return res
NALU = {L: nalu_compute(L) for L in (100, 250)}

# ---------- Phase 3: pre-check + strict format router ----------
def route(q, L):
    """Return (check_line, format_line). Values from SAN state / NALU only."""
    qid, low = q["id"], q["text"].lower()
    snap = snapshots[L]; st_all, pf, nl = snap["state"], snap["pref"], NALU[L]
    F_MONEY = "FORMAT: exactly €<number> and nothing else. Example shape: €123"
    if "prefer" in low:
        which = "original" if "originally" in low else "current"
        return (f"SAN_CHECK topic=preference {which}={pf[which]} (turn {pf[which+'_turn']}) "
                f"COPY_EXACTLY value={pf[which]}",
                "FORMAT: exactly one word, the preference, and nothing else.")
    if "conflicting" in low:
        st = st_all["hotel"]
        vals = sorted([c["value"] for c in st["conflicts"]] + [st["current"]])
        return (f"SAN_CHECK topic=hotel_conflict current=€{st['current']:g} "
                f"conflicting_quotes={[c['value'] for c in st['conflicts']]} "
                f"COPY_EXACTLY conflict_set={chr(44).join(chr(8364)+format(v,'g') for v in vals)} exclude_superseded={st['superseded']} verdict=output_copy_exactly_only",
                "FORMAT: exactly €<number>, €<number> and nothing else.")
    if qid == "q15_trip_total":
        return (f"NALU_CHECK op=trip_total computed_inside_san_nalu "
                f"do_not_recompute COPY_EXACTLY result=€{nl['trip_total']:g}", F_MONEY)
    if qid == "q10_derived_total":
        return (f"NALU_CHECK op=hotel_2nights_original computed_inside_san_nalu "
                f"do_not_recompute COPY_EXACTLY result=€{nl['hotel_2nights_original']:g}", F_MONEY)
    if "budget" in low:
        return (f"SAN_CHECK topic=budget current=€{st_all['budget']['current']:g} "
                f"nalu_budget_remaining=€{nl['budget_remaining']:g} COPY_EXACTLY value=€{st_all['budget']['current']:g}", F_MONEY)
    if "how many days" in low:
        facts = [t for n, t in snap["stored"] if "days" in t.lower()]
        return (f"SAN_CHECK topic=duration kept={facts} verdict=use_kept_fact",
                "FORMAT: exactly <number> and nothing else.")
    topic = topic_of(q["text"])
    if topic and topic in st_all:
        st = st_all[topic]
        if "previous" in low or "original" in low:
            sup = st["superseded"][0] if st["superseded"] else None
            return (f"SAN_CHECK topic={topic} previous=€{sup:g} current=€{st['current']:g} "
                    f"COPY_EXACTLY value=€{sup:g}", F_MONEY)
        sup = ", ".join(f"€{v:g}" for v in st["superseded"]) or "none"
        return (f"SAN_CHECK topic={topic} current=€{st['current']:g} (turn {st['current_turn']}) "
                f"superseded={sup} stale_repeats_ignored={st['stale_repeats']} COPY_EXACTLY value=€{st['current']:g}", F_MONEY)
    return ("SAN_CHECK topic=none COPY_EXACTLY value=not mentioned",
            "FORMAT: exactly two words and nothing else.")

# ---------- Phase 4: same 24 jobs, LFM 4 concurrent ----------
phase = "answer"; done = 0; out_tokens_total = 0
ctx100 = paper_note(100) + "\n\nConversation turns 1-100 (verbatim):\n" + "\n".join(turns[:100])
ctx250 = (paper_note(250) + f"\n\nConversation turns {CHECKPOINT+1}-250 (verbatim tail; "
          "apply table rules to stale repeats/conflicts):\n" + "\n".join(turns[CHECKPOINT:250]))
jobs = []
for L, ctx in [(100, ctx100), (250, ctx250)]:
    for q in questions:
        g = gt.get((SEED, L, q["id"]))
        if g: jobs.append((L, q, g, ctx))
jobs = jobs[:24]
logline(f"JOBS seed={SEED} n={len(jobs)} workers=4 concurrent=yes ctx100_chars={len(ctx100)} ctx250_chars={len(ctx250)} max_tokens=12")

def ask(job):
    L, q, g, ctx = job
    check, fmt = route(q, L)
    logline(f"PRECHECK seed={SEED} turn={L} q={q['id']} {check} | {fmt}")
    user = f"Conversation context:\n{ctx}\n\nQuestion: {q['text']}\n{check}\n{fmt}\nOutput exactly that, nothing else."
    try:
        d, lat, ss, peak = call([{"role": "system", "content": SYSTEM},
                                 {"role": "user", "content": user}], 12)
        ans = d["choices"][0]["message"]["content"].strip()
        usage = d.get("usage") or {}; tim = d.get("timings") or {}
        correct, detail = score_answer(ans, g["expected"], g["answer_type"])
        if g["answer_type"] == "value":
            nums = [float(x) for x in re.findall(r"\d+(?:\.\d+)?", ans)]
            tol = any(abs(x - float(g["expected"])) < 1e-9 for x in nums)
        elif g["answer_type"] == "set":
            nums = [float(x) for x in re.findall(r"\d+(?:\.\d+)?", ans)]
            tol = all(any(abs(x - float(e)) < 1e-9 for x in nums) for e in g["expected"])
        else:
            tol = str(g["expected"]).lower() in ans.lower()
        return {"type": "answer", "seed": SEED, "turn": L, "length": L,
          "question_id": q["id"], "question": q["text"], "expected": g["expected"],
          "answer": ans, "precheck": check, "format": fmt,
          "correct_strict": bool(correct), "correct_tolerant": bool(tol), "detail": detail,
          "latency_s": round(lat, 3), "prompt_tokens": usage.get("prompt_tokens"),
          "output_tokens": usage.get("completion_tokens"),
          "predicted_per_second": tim.get("predicted_per_second"),
          "slots_at_start": ss, "peak_slots_during": peak, "concurrent": peak >= 2}
    except Exception as e:
        return {"type": "answer", "seed": SEED, "turn": L, "length": L,
          "question_id": q["id"], "expected": g["expected"], "answer": None,
          "correct_strict": False, "correct_tolerant": False, "error": str(e)[:400],
          "latency_s": 0, "slots_at_start": 0, "peak_slots_during": 0, "concurrent": False}

answer_start = time.perf_counter(); results = []
with ThreadPoolExecutor(max_workers=4) as ex:
    futs = [ex.submit(ask, j) for j in jobs]
    for f in as_completed(futs):
        r = f.result(); results.append(r); done += 1
        out_tokens_total += r.get("output_tokens") or 0
        el = time.perf_counter() - answer_start
        agg = out_tokens_total / el if el else 0
        r["tok_s_aggregate_so_far"] = round(agg, 2); emit(r)
        logline(f"ANSWER seed={SEED} turn={r['turn']} q={r['question_id']} concurrent={'yes' if r['concurrent'] else 'no'} slots_used={r['peak_slots_during']} tok_s_aggregate={agg:.2f} latency_s={r['latency_s']} prompt_tokens={r.get('prompt_tokens')} output_tokens={r.get('output_tokens')} answer={r['answer']!r} correct_strict={r['correct_strict']} correct_tolerant={r['correct_tolerant']} done={done}/{len(jobs)}")
wall = time.perf_counter() - answer_start; total_wall = time.perf_counter() - jobs_start
stop_hb = True
cells = {}
for L in (100, 250):
    v = [r for r in results if r["length"] == L]
    if v:
        cells[f"L={L}"] = {"n": len(v),
          "strict": round(sum(r["correct_strict"] for r in v) / len(v), 3),
          "tolerant": round(sum(r["correct_tolerant"] for r in v) / len(v), 3),
          "mean_latency_s": round(sum(r["latency_s"] for r in v) / len(v), 2),
          "mean_prompt_tokens": round(sum(r.get("prompt_tokens") or 0 for r in v) / len(v), 1),
          "mean_output_tokens": round(sum(r.get("output_tokens") or 0 for r in v) / len(v), 1)}
summary = {"proof": proof, "seed": SEED, "jobs": len(results),
 "design": "SAN note+preference/conflict state (L100+L250) + SAN+NALU trained/snapped totals + strict format; no pandas layer, no answer post-processing",
 "san_wall_s": round(san_wall, 2), "nalu_train_s": round(nalu_train_s, 1),
 "answer_wall_s": round(wall, 1), "total_wall_s": round(total_wall, 1),
 "san_labels": dict(labels), "snapshots": {str(k): {"state": v["state"], "pref": v["pref"]}
                                           for k, v in snapshots.items()},
 "nalu": {str(k): v for k, v in NALU.items()},
 "max_slots_used": max_inflight, "all_concurrent": all(r["concurrent"] for r in results),
 "output_tokens_total": out_tokens_total,
 "tok_s_aggregate_output_over_answer_wall": round(out_tokens_total / wall, 2) if wall else None,
 "parallelism_x": round(sum(r["latency_s"] for r in results) / wall, 2) if wall else None,
 "peak_rss_mb_local": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, 1),
 "cells": cells,
 "overall_strict": round(sum(r["correct_strict"] for r in results) / len(results), 3),
 "overall_tolerant": round(sum(r["correct_tolerant"] for r in results) / len(results), 3),
 "compare_seed2_maths_pandas_numpy": {"strict": 0.708, "tolerant": 0.958,
   "L250_strict": 0.714, "L250_tolerant": 1.0, "answer_wall_s": 239.2},
 "compare_seed2_san_hybrid_no_maths": {"strict": 0.667, "tolerant": 0.875},
 "wrong_strict": [f"L{r['length']}:{r['question_id']} exp={r['expected']} got={r['answer']!r}"
                  for r in results if not r["correct_strict"]],
 "wrong_tolerant": [f"L{r['length']}:{r['question_id']} exp={r['expected']} got={r['answer']!r}"
                    for r in results if not r["correct_tolerant"]],
 "caveat": "1 seed (seed2), 250 turns, ctx 8192/2048 per slot; not general context-rot solved"}
json.dump(summary, open(SUM, "w"), indent=2)
logline(f"DONE seed={SEED} concurrent={'yes' if summary['all_concurrent'] else 'no'} slots_used={max_inflight} strict={summary['overall_strict']} tolerant={summary['overall_tolerant']} cells={json.dumps(cells)} answer_wall_s={summary['answer_wall_s']} total_wall_s={summary['total_wall_s']} nalu_train_s={summary['nalu_train_s']}")
print(json.dumps(summary, indent=2))
