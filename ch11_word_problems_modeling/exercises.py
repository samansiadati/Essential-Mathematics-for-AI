"""Chapter 11: coding exercises (lab exercises L1-L6 from the book).

Fill in each function, then compare with solutions.py.
"""


def l1_combined_time(times):
    """L1: hours to finish one job when several workers (or pipes) act together.
    `times` holds the hours each needs alone; a NEGATIVE time is a drain that
    undoes work. Use fractions.Fraction so the answer is exact. Raise
    ValueError if the combined rate is zero or negative (the job never ends).
    Examples: [5, 3] -> 15/8; [4, -6] -> 12."""
    raise NotImplementedError


def l2_mixture_amount(volume, conc, add_conc, target):
    """L2: litres x of an `add_conc` solution to add to `volume` litres of a
    `conc` solution so the mixture has concentration `target`
    (conc*volume + add_conc*x = target*(volume + x)). Exact Fractions.
    Raise ValueError unless conc <= target <= add_conc (or the reverse) and
    target != add_conc."""
    raise NotImplementedError


def l3_percent_chain(start, changes_pct):
    """L3: apply successive percentage changes to `start`. Return
    (values, net_percent) where values lists the amount before and after each
    change (length len(changes_pct) + 1) and net_percent is the overall
    percentage change from start to the end. Use Fractions. Example:
    (100, [-20, 20]) gives values 100, 80, 96 and net -4."""
    raise NotImplementedError


def l4_solve_2x2(a1, b1, c1, a2, b2, c2):
    """L4: solve a1 x + b1 y = c1, a2 x + b2 y = c2 exactly with Cramer's rule
    and return (x, y) as Fractions. Raise ValueError when the determinant is 0
    (no unique solution)."""
    raise NotImplementedError


def l5_fit_line(x, y):
    """L5: least-squares line y = m x + b from the closed form
    m = sum((x - mean x)(y - mean y)) / sum((x - mean x)^2), b = mean y - m mean x.
    Return (m, b, r2) where r2 = 1 - SS_res / SS_tot. Compare with np.polyfit."""
    raise NotImplementedError


def l6_bigram_model(tokens):
    """L6 (challenge): estimate P(next | previous) = count(prev, next) / count(prev)
    from a list of tokens. Return a dict of dicts: model[prev][next] = probability.
    Also write sentence_probability(model, words) = product of the bigram
    probabilities along the sentence (0 for an unseen pair)."""
    raise NotImplementedError


def l6_sentence_probability(model, words):
    """L6 (second part): product of model[prev][next] along `words`, 0.0 if unseen."""
    raise NotImplementedError
