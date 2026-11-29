"""Body size and score of the alligator from one formula, so an alligator is as long as its score says (owner,
2026-11-26). Used by apply.py (animal file size bounds, ragdoll sizes), mods/crocodile_test/patch_scorer.py (server
score) and crocodile_test/apply.py (rescoring). Standard library only (the scorer patch runs with Python 3.15).

The game (CAnimalPopulation::RandomizeAnimalWeight, 0x66A8A0) sets
    size = clamp(SIZE_MIN + (SIZE_MAX - SIZE_MIN) x ((kg - 40) / (450 - 40) + 0.1), SIZE_MIN, SIZE_MAX)
(40 = female minimum, 450 = male maximum), so the length is linear in the weight; from 409 kg on it stays at the maximum.
Score = length in centimetres (owner, 2026-11-27; feet before) = 100 x MODEL_LENGTH x size: 40 kg = 183 cm,
100 kg = 218 cm, 150 kg = 246 cm, 300 kg = 333 cm, 409 kg and more = 395 cm.
"""
MODEL_LENGTH = 1.55                       # m, snout to tail tip at size 1.0 (the installed model)
SIZE_MIN, SIZE_MAX = 1.03, 2.55
KG_FEMALE_MIN, KG_MALE_MAX = 40.0, 450.0
RAGDOLL_SIZES = tuple(range(100, 260, 10))     # tens of percent, truncated: SIZE_MIN 1.03 -> 100, SIZE_MAX 2.55 -> 250


def size(kg):
    t = (kg - KG_FEMALE_MIN) / (KG_MALE_MAX - KG_FEMALE_MIN) + 0.1
    return min(SIZE_MAX, max(SIZE_MIN, SIZE_MIN + (SIZE_MAX - SIZE_MIN) * t))


def length_cm(kg):
    return round(100 * MODEL_LENGTH * size(kg), 2) if kg > 0 else 0.0
