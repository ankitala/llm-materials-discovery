import math

from .actions import apply_action


def reward(delta, probability):
    if not math.isfinite(delta) or not 0 <= probability <= 1:
        raise ValueError("Invalid score")
    if delta > 0 and probability > 0.6:
        return 2.0 * delta
    if delta < 0 and probability < 0.4:
        return 1.5 * delta
    return 0.0


def batch_values(values, count):
    numbers = [float(v) for v in values]
    if len(numbers) != count or not all(map(math.isfinite, numbers)):
        raise ValueError("Invalid batch of scores")
    return numbers


def score_group(formula, initial, completions, current, values, preferences):
    edits = [apply_action(formula, text) for text in completions]
    distinct = list(dict.fromkeys(f for valid, f in edits if valid))
    if not distinct:
        return [-5.0] * len(edits)
    eta = batch_values(values(distinct, current), len(distinct))
    pairs = [(formula, f) for f in distinct]
    probabilities = batch_values(preferences(pairs, current), len(distinct))
    scores = {
        f: reward(initial - v, p) for f, v, p in zip(distinct, eta, probabilities, strict=True)
    }
    return [scores[f] if valid else -5.0 for valid, f in edits]
