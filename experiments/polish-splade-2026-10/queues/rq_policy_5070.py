"""Pure R/Q score transforms and decision rules."""
import math


def minmax(values):
    if not values or any(not math.isfinite(float(v)) for v in values):
        raise ValueError('Expected finite nonempty teacher scores')
    low, high = min(values), max(values)
    return [(v-low)/(high-low) for v in values] if high > low else [0.] * len(values)


def ensemble(parts):
    normalized = [minmax(values) for values in parts]
    if len({len(v) for v in normalized}) != 1:
        raise ValueError('Teacher candidate orders/lengths differ')
    return [sum(values)/len(normalized) for values in zip(*normalized)]


def positive_probability(values, temperature, positive_index=0):
    maximum = max(values)
    weights = [math.exp((value-maximum)/temperature) for value in values]
    return weights[positive_index]/sum(weights)


def r0_decision(scores):
    baseline = scores['current_proxy']
    candidates = {name: scores[name] for name in ('rerankers', 'all')}
    best = max(candidates, key=candidates.get)
    return {'baseline': baseline, 'best_ensemble': best, 'gain': candidates[best]-baseline,
            'run_R1': candidates[best]-baseline >= 1.-1e-9,
            'threshold': '>=1 tiny10 reranking point versus T1-B+PolDense proxy',
            'selection_warning': 'Teacher selected on tiny10; read student gain primarily on heldout8'}


def arm_wins(candidate, control):
    a = candidate['tiny10']['score'] - control['tiny10']['score']
    b = candidate['heldout8']['score'] - control['heldout8']['score']
    return {'tiny10_delta': a, 'heldout8_delta': b, 'both_ge_0_2': a >= .2-1e-9 and b >= .2-1e-9,
            'postings_delta': candidate['cost']['metrics']['postings_per_query']-control['cost']['metrics']['postings_per_query']}
