"""Chapter 10: coding exercises (lab exercises L1-L6 from the book).

Fill in each function. Check your work against solutions.py only after
you have tried them yourself.
"""


def l1_classify(seq):
    """L1: classify a list of at least 3 numbers. Return a dict:
    {"arithmetic": d} if consecutive differences are all equal to d,
    {"geometric": r} if consecutive ratios are all equal to r (every term
    must be non-zero), both keys if both hold (e.g. 5, 5, 5), and {} if
    neither. Use fractions.Fraction so that the test is exact, and raise
    ValueError for fewer than 3 terms."""
    raise NotImplementedError


def l2_geometric_sum(a1, r, n):
    """L2: S_n = a1 + a1 r + ... + a1 r^(n-1) from the closed form
    a1 (1 - r^n) / (1 - r), with the special case r = 1 (the sum is n * a1).
    Use Fractions for ints so the answer is exact, and check against a plain
    loop for many (a1, r, n), including r = 1 and negative r."""
    raise NotImplementedError


def l3_terms_needed(a1, r, eps):
    """L3: for a geometric series with |r| < 1, return the smallest n >= 1 with
    |S - S_n| < eps, where S = a1 / (1 - r) and S - S_n = a1 r^n / (1 - r).
    Use logarithms for a first guess, then repair the answer with a loop so
    that it is exactly right. Raise ValueError if |r| >= 1."""
    raise NotImplementedError


def l4_discounted_return(rewards, gamma):
    """L4: G = sum of gamma^t * r_t over the list. Also write
    effective_horizon(gamma, coverage) below: the smallest N with
    1 - gamma**N >= coverage."""
    raise NotImplementedError


def l4_effective_horizon(gamma, coverage=0.95):
    """L4 (second part): smallest N with 1 - gamma**N >= coverage, for
    0 < gamma < 1 and 0 < coverage < 1."""
    raise NotImplementedError


def l5_ema(xs, beta=0.9, bias_correction=True):
    """L5: exponential moving average m_t = beta m_(t-1) + (1-beta) x_t with
    m_0 = 0. If bias_correction is True divide m_t by 1 - beta**t. Return a
    NumPy array. Show that the corrected average of a constant sequence is
    that constant at every step."""
    raise NotImplementedError


def l6_loan_schedule(principal, annual_rate, months):
    """L6 (challenge): level-payment loan with monthly rate i = annual_rate/12.
    Return (payment, rows) where payment = principal * i / (1 - (1+i)**-months)
    (principal / months when i = 0) and each row is
    (month, interest, principal_paid, balance_after). The final balance must
    be 0 (up to rounding). Check that the payments' present value
    sum(payment * (1+i)**-k) equals the principal."""
    raise NotImplementedError
