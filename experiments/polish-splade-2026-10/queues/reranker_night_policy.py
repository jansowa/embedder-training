"""Frozen normalization choice, with heldout8 taking precedence over tiny10."""


def normalization_choice(c0, global_arm, r1, control):
    delta_h = global_arm['heldout8']['score'] - r1['heldout8']['score']
    delta_t = global_arm['tiny10']['score'] - r1['tiny10']['score']
    c0_h = c0['heldout8']['score'] - control['heldout8']['score']
    c0_t = c0['tiny10']['score'] - control['tiny10']['score']
    if delta_h >= .2:
        choice, reason = 'global', 'R1-gt improves heldout8 over R1 by at least 0.2'
    elif delta_h <= -.2:
        choice, reason = 'minmax61', 'R1-gt loses at least 0.2 heldout8; retain per-row normalization over full61'
    elif delta_t >= .2:
        choice, reason = 'global', 'Heldout8 inconclusive, R1-gt improves tiny10 by at least 0.2'
    elif delta_t <= -.2:
        choice, reason = 'minmax61', 'Heldout8 inconclusive, R1-gt loses at least 0.2 tiny10'
    elif c0_h <= -.2 or c0_t <= -.2:
        choice, reason = 'global', 'R1-gt inconclusive, C0 suggests harm from minmax11; exploratory choice'
    else:
        choice, reason = 'minmax61', 'Neither control shows clear harm; extend normalization to all candidates'
    return dict(normalization=choice, reason=reason, global_vs_R1_heldout8=delta_h,
                global_vs_R1_tiny10=delta_t, C0_vs_T1B_heldout8=c0_h, C0_vs_T1B_tiny10=c0_t,
                note='Single seed; normalization choice is not confirmation of a causal effect')
