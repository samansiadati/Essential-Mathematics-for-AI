"""Chapter 3: coding exercises (lab exercises L1-L6 from the book).

Fill in each function. Check your work against solutions.py only after
you have tried them yourself.
"""


def l1_simplify(a, b):
    """L1: return (numerator, denominator) in lowest terms, denominator > 0.
    Implement Euclid's algorithm yourself (do not use math.gcd or
    fractions.Fraction). Raise ZeroDivisionError if b == 0."""
    raise NotImplementedError


def l2_decimal_expansion(a, b):
    """L2: long division of a/b (a >= 0, b > 0). Return
    (integer_part, non_repeating_digits, repeating_digits) as strings.
    Examples: (1, 6) -> ("0", "1", "6");  (1, 7) -> ("0", "", "142857");
    (3, 40) -> ("0", "075", "").  Hint: remember the remainders you have
    seen; a repeated remainder means the digits repeat."""
    raise NotImplementedError


def l3_repeating_to_fraction(non_repeating, repeating):
    """L3: the number 0.<non_repeating><repeating repeating forever> as a
    fractions.Fraction. Examples: ("", "27") -> 3/11; ("1", "6") -> 1/6;
    ("08", "3") -> 1/12."""
    raise NotImplementedError


def l4_percent_change(old, new):
    """L4a: percent change from old to new (relative to old)."""
    raise NotImplementedError


def l4_net_change(changes):
    """L4b: net percent change after successive percent changes, e.g.
    [50, -50] -> -25.0."""
    raise NotImplementedError


def l5_metrics(tp, fp, fn, tn):
    """L5: return a dict with accuracy, precision, recall, f1, specificity
    and baseline (accuracy of always predicting the majority class), all as
    fractions between 0 and 1. Never raise ZeroDivisionError: use 0.0 when a
    denominator is zero, and say in a comment why that is a reasonable
    choice."""
    raise NotImplementedError


def l6_is_terminating(a, b, base=10):
    """L6 (challenge): True if a/b has a terminating expansion in the given
    base. Use the rule: in lowest terms, the denominator may only contain
    prime factors of the base. Test it with base 10 and with base 2, and
    use base 2 to predict which 1/n are stored exactly as floats."""
    raise NotImplementedError
