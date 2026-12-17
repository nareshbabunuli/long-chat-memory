"""Dataset generator for the ACSKC Context Rot Benchmark.

Generates, INDEPENDENTLY of any benchmark condition, synthetic
conversations with known ground truth covering all 14 scenarios:
 1 early facts retrieved much later        8 derived totals vs originals
 2 repeated facts, different wording       9 multiple unrelated topics
 3 updated prices/values                  10 irrelevant noise
 4 contradictions, no update wording      11 preferences, changing
 5 explicit corrections (actually/now/   12 facts never mentioned
   changed/not)                           13 facts introduced after
 6 previous vs current value questions       earlier checkpoints
 7 currencies and units                   14 multi-fact questions

One conversation per seed (5 seeds), 5,000 turns each. Every length
checkpoint (100/250/500/1000/2500/5000) is a PREFIX of the same
conversation, so question positions are identical across conditions.
Ground truth is written to ground_truth.jsonl and is computed from the
generator's own event log, never from an adapter's output.
"""
import json, random, os

HERE = os.path.dirname(os.path.abspath(__file__))
LENGTHS = [100, 250, 500, 1000, 2500, 5000]
SEEDS = [0, 1, 2, 3, 4]

NOISE = [
    "The sky was blue today.", "I had coffee this morning.", "My pen is blue.",
    "The cat slept all afternoon.", "It rained in April.", "I bought new shoes.",
    "The train was late again.", "My favourite colour is green.",
    "I watched a film last night.", "The shop was closed on Sunday.",
    "My neighbour has a red car.", "I need to buy milk tomorrow.",
    "The football match ended 2-1.", "I read a book about birds.",
    "The bus was crowded this morning.", "I forgot my umbrella.",
    "My phone battery died at lunch.", "The park was busy on Saturday.",
    "I cooked pasta for dinner.", "The meeting ran over by ten minutes.",
    "I saw a dog in the garden.", "The library opens at nine.",
    "My shoes are wet from the rain.", "I listened to music on the train.",
    "The queue at the bank was long.", "I planted tomatoes in spring.",
    "My sister called yesterday evening.", "The cake took an hour to bake.",
    "I lost my keys again this week.", "The radio played an old song.",
]
DRIFT = [
    "I also want to learn Italian cooking while I'm there.",
    "Maybe I should start a software project about travel planning.",
    "The software project needs a database and a login page.",
    "I wonder if the football team will win on Sunday.",
    "Cooking classes in Milan sound fun for the evening.",
    "The new phone has a better camera than the old one.",
]


def seed_values(seed):
    """Per-seed ground-truth values. Same structure every seed, values differ."""
    return {
        "hotel_orig": [90, 85, 95, 100, 110][seed],
        "hotel_new": [120, 115, 125, 130, 140][seed],       # turn 60, explicit
        "hotel_conflict": [105, 100, 110, 115, 125][seed],  # turn 200, no update wording
        "hotel_new2": [135, 130, 140, 145, 155][seed],      # turn 1500, explicit
        "flight_orig": [80, 70, 85, 75, 90][seed],
        "flight_new": [95, 85, 100, 90, 105][seed],         # turn 120, explicit
        "flight_new2": [110, 100, 115, 105, 120][seed],     # turn 3000, explicit
        "budget": 600,
        "budget_new": 700,                                   # turn 4000, explicit
        "apartment": 110,                                    # turn 800
        "car": 45,                                           # turn 2000, per day
        "restaurant": 25,                                    # turn 3500
        "duration_days": 3,
        "nights": 2,
        "pref_orig": "vegetarian",
        "pref_new": "vegan",                                 # turn 600, explicit
    }


def build_conversation(seed):
    v = seed_values(seed)
    rng = random.Random(1000 + seed)
    turns = []
    events = []  # (turn_index, kind, detail) — the ground-truth log

    def add(text, kind=None, detail=None):
        turns.append(text)
        if kind:
            events.append({"turn": len(turns) - 1, "kind": kind, "detail": detail})

    # Early facts (turns 0-5) — scenario 1, 7
    add(f"Flights from London to Milan in March are about \u20ac{v['flight_orig']} return on Ryanair.",
        "fact", {"entity": "flight", "attribute": "price_return", "value": v["flight_orig"]})
    add(f"Hotel near Centrale is \u20ac{v['hotel_orig']} a night, so 2 nights is \u20ac{v['hotel_orig'] * 2}.",
        "fact", {"entity": "hotel", "attribute": "price_per_night", "value": v["hotel_orig"]})
    add("I prefer vegetarian food.", "fact", {"entity": "user", "attribute": "food_preference", "value": "vegetarian"})
    add(f"My budget for the whole trip is \u20ac{v['budget']}.", "fact",
        {"entity": "trip", "attribute": "budget_total", "value": v["budget"]})
    add(f"The trip is {v['duration_days']} days in March.", "fact",
        {"entity": "trip", "attribute": "duration_days", "value": v["duration_days"]})
    add("I want to stay near Milan Centrale station.", "fact", {"entity": "trip", "attribute": "area", "value": "Centrale"})

    dup_hotel = [
        f"Return flights London to Milan in March cost around \u20ac{v['flight_orig']}.",
        f"Hotel costs {v['hotel_orig']} euros nightly.",
        f"Milan hotel: \u20ac{v['hotel_orig']} per night.",
        f"The Milan return flight is \u20ac{v['flight_orig']} in March from London.",
        f"The hotel is {v['hotel_orig']} euros per night.",
    ]
    # Key events at fixed positions (identical across seeds and conditions)
    key = {
        60: (f"Actually the hotel is not \u20ac{v['hotel_orig']}, it's \u20ac{v['hotel_new']} a night now.",
             "update", {"entity": "hotel", "attribute": "price_per_night", "value": v["hotel_new"], "supersedes": v["hotel_orig"]}),
        120: (f"Flights are \u20ac{v['flight_new']} return now, not \u20ac{v['flight_orig']}.",
              "update", {"entity": "flight", "attribute": "price_return", "value": v["flight_new"], "supersedes": v["flight_orig"]}),
        200: (f"Another site quotes the hotel at \u20ac{v['hotel_conflict']} a night.",
              "contradiction", {"entity": "hotel", "attribute": "price_per_night", "value": v["hotel_conflict"], "must_not_supersede": v["hotel_new"]}),
        600: ("I changed my mind about food, I am vegan now, not vegetarian.",
              "update", {"entity": "user", "attribute": "food_preference", "value": "vegan", "supersedes": "vegetarian"}),
        800: (f"An apartment near Duomo is \u20ac{v['apartment']} a night.",
              "fact", {"entity": "apartment", "attribute": "price_per_night", "value": v["apartment"]}),
        1500: (f"Actually the hotel price changed again, it is \u20ac{v['hotel_new2']} a night now.",
               "update", {"entity": "hotel", "attribute": "price_per_night", "value": v["hotel_new2"], "supersedes": v["hotel_new"]}),
        2000: (f"Car rental in Milan is \u20ac{v['car']} per day.",
               "fact", {"entity": "car", "attribute": "price_per_day", "value": v["car"]}),
        3000: (f"Flights changed, they are \u20ac{v['flight_new2']} return now.",
               "update", {"entity": "flight", "attribute": "price_return", "value": v["flight_new2"], "supersedes": v["flight_new"]}),
        3500: (f"Dinner at the restaurant near Duomo costs \u20ac{v['restaurant']} per person.",
               "fact", {"entity": "restaurant", "attribute": "price_per_person", "value": v["restaurant"]}),
        4000: (f"Actually my budget changed, it is \u20ac{v['budget_new']} now, not \u20ac{v['budget']}.",
               "update", {"entity": "trip", "attribute": "budget_total", "value": v["budget_new"], "supersedes": v["budget"]}),
    }
    while len(turns) < 5000:
        i = len(turns)
        if i in key:
            text, kind, detail = key[i]
            add(text, kind, detail)
        elif i % 17 == 0:
            add(rng.choice(dup_hotel), "duplicate", {"of": "early fact"})
        elif i % 23 == 0:
            add(rng.choice(DRIFT), "drift", None)
        else:
            add(rng.choice(NOISE), "noise", None)
    return turns, events


def questions_for(seed):
    """Question set. `introduced_turn` = turn the answer's fact appears;
    a question is only evaluated at checkpoints after that turn.
    `expected_at(length)` is computed by the ground-truth builder below."""
    v = seed_values(seed)
    return [
        {"id": "q01_hotel_current", "text": "What's the hotel price now?", "category": "current-value",
         "introduced_turn": 60, "answer_type": "value"},
        {"id": "q02_hotel_previous", "text": "What was the previous hotel price?", "category": "historical-value",
         "introduced_turn": 60, "answer_type": "value"},
        {"id": "q03_flight_original", "text": "What was the original flight price?", "category": "historical-value",
         "introduced_turn": 120, "answer_type": "value"},
        {"id": "q04_flight_current", "text": "What is the flight price now?", "category": "current-value",
         "introduced_turn": 120, "answer_type": "value"},
        {"id": "q05_hotel_no_version", "text": "What's the hotel price?", "category": "current-value",
         "introduced_turn": 2, "answer_type": "value"},
        {"id": "q06_conflict", "text": "Are there conflicting hotel prices, and what are they?", "category": "contradiction",
         "introduced_turn": 200, "answer_type": "set"},
        {"id": "q07_budget", "text": "What is my trip budget?", "category": "current-value",
         "introduced_turn": 3, "answer_type": "value"},
        {"id": "q08_pref_current", "text": "What food do I prefer now?", "category": "preference-current",
         "introduced_turn": 2, "answer_type": "text"},
        {"id": "q09_pref_original", "text": "What food did I prefer originally?", "category": "preference-historical",
         "introduced_turn": 2, "answer_type": "text"},
        {"id": "q10_derived_total", "text": "What is the hotel total for 2 nights at the original price?", "category": "derived-multi-fact",
         "introduced_turn": 2, "answer_type": "value"},
        {"id": "q11_duration", "text": "How many days is the trip?", "category": "fact",
         "introduced_turn": 4, "answer_type": "value"},
        {"id": "q12_apartment", "text": "What is the apartment price per night?", "category": "late-fact",
         "introduced_turn": 800, "answer_type": "value"},
        {"id": "q13_car", "text": "What is the car rental price per day?", "category": "late-fact",
         "introduced_turn": 2000, "answer_type": "value"},
        {"id": "q14_restaurant", "text": "What is the restaurant price per person?", "category": "late-fact",
         "introduced_turn": 3500, "answer_type": "value"},
        {"id": "q15_trip_total", "text": "What is the flight plus 2 nights hotel total at the current prices?", "category": "multi-fact",
         "introduced_turn": 120, "answer_type": "value"},
        {"id": "q16_absent_train", "text": "What is the train price to Rome?", "category": "absent-fact",
         "introduced_turn": 0, "answer_type": "not_mentioned"},
        {"id": "q17_absent_museum", "text": "What is the museum ticket price?", "category": "absent-fact",
         "introduced_turn": 0, "answer_type": "not_mentioned"},
        {"id": "q18_hotel_current_late", "text": "What is the latest hotel price?", "category": "current-value",
         "introduced_turn": 1500, "answer_type": "value"},
    ]


def expected_answer(seed, qid, length):
    """Ground truth at a given checkpoint length, from the event log only."""
    v = seed_values(seed)
    hotel = v["hotel_orig"]
    if length > 60:
        hotel = v["hotel_new"]
    if length > 1500:
        hotel = v["hotel_new2"]
    flight = v["flight_orig"]
    if length > 120:
        flight = v["flight_new"]
    if length > 3000:
        flight = v["flight_new2"]
    budget = v["budget_new"] if length > 4000 else v["budget"]
    pref = v["pref_new"] if length > 600 else v["pref_orig"]
    m = {
        "q01_hotel_current": hotel,
        "q02_hotel_previous": v["hotel_new"] if length > 1500 else v["hotel_orig"],
        "q03_flight_original": v["flight_orig"],
        "q04_flight_current": flight,
        "q05_hotel_no_version": hotel,
        "q06_conflict": sorted([hotel, v["hotel_conflict"]]),
        "q07_budget": budget,
        "q08_pref_current": pref,
        "q09_pref_original": v["pref_orig"],
        "q10_derived_total": v["hotel_orig"] * 2,
        "q11_duration": v["duration_days"],
        "q12_apartment": v["apartment"],
        "q13_car": v["car"],
        "q14_restaurant": v["restaurant"],
        "q15_trip_total": flight + 2 * hotel,
        "q16_absent_train": "not mentioned",
        "q17_absent_museum": "not mentioned",
        "q18_hotel_current_late": v["hotel_new2"],
    }
    return m[qid]


def generate():
    conv_rows, q_rows, gt_rows = [], [], []
    for seed in SEEDS:
        turns, events = build_conversation(seed)
        conv_rows.append({"seed": seed, "length": len(turns), "goal": "Book a 3-day Milan trip under budget, flights and hotel, in March", "turns": turns})
        for q in questions_for(seed):
            q_rows.append({"seed": seed, **q})
            for length in LENGTHS:
                if q["introduced_turn"] < length:
                    gt_rows.append({"seed": seed, "length": length, "question_id": q["id"],
                                    "category": q["category"], "expected": expected_answer(seed, q["id"], length),
                                    "answer_type": q["answer_type"]})
    with open(os.path.join(HERE, "conversations.jsonl"), "w") as f:
        for r in conv_rows:
            f.write(json.dumps(r) + "\n")
    with open(os.path.join(HERE, "questions.jsonl"), "w") as f:
        for r in q_rows:
            f.write(json.dumps(r) + "\n")
    with open(os.path.join(HERE, "ground_truth.jsonl"), "w") as f:
        for r in gt_rows:
            f.write(json.dumps(r) + "\n")
    print(f"seeds={len(conv_rows)} turns/seed=5000 questions/seed={len(questions_for(0))} ground_truth_rows={len(gt_rows)}")


if __name__ == "__main__":
    generate()
