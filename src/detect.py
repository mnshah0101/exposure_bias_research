"""Streaming repetition-loop detector over token ids.

Fires at the first position t where, within the trailing window of W tokens, some n-gram has
occurred >= k times. Equivalent to an online detector (causal), so it can be applied post-hoc to
a full trace to find the exact token at which a runtime detector would have triggered.

Returns (fired, t_fire, loop_start): loop_start = position of the first occurrence (in window)
of the repeated n-gram, i.e. where the repeated content began; the fallback truncates there.
"""
from collections import defaultdict, deque

import numpy as np

DEFAULT = dict(n=32, k=4, window=2048)


def detect(ids, n=DEFAULT["n"], k=DEFAULT["k"], window=DEFAULT["window"], ignore=None):
    """ignore: optional callable(start_idx) -> bool; n-grams for which it returns True are excluded
    (used to skip verbatim quotes of the problem statement)."""
    h = _hashes_fast(ids, n)
    occ = defaultdict(deque)  # hash -> start positions within window
    banned = set()
    for i in range(len(h)):
        if h[i] in banned:
            continue
        end = i + n  # n-gram covers ids[i:end]; it is "seen" once token end-1 is generated
        q = occ[h[i]]
        while q and q[0] < end - window:
            q.popleft()
        q.append(i)
        if len(q) >= k:
            if ignore is not None and ignore(i):
                banned.add(h[i])
                continue
            return True, end, int(q[0])
    return False, None, None


def prompt_quote_filter(tok, ids, problem, frac=0.5, n=20):
    """ignore(i): True if >= frac of the n-gram's text is a verbatim slice of the problem statement
    (the model re-quoting the question while verifying is not degenerate repetition)."""
    from difflib import SequenceMatcher
    norm = lambda x: " ".join(x.split())
    P = norm(problem)
    def ignore(i):
        t = norm(tok.decode(ids[i:i + n]))
        m = SequenceMatcher(None, t, P, autojunk=False).find_longest_match(0, len(t), 0, len(P))
        return m.size >= frac * len(t)
    return ignore


def _hashes_fast(ids, n):
    """Pure-python rolling hash (faster than numpy scalar loop for this access pattern)."""
    M = (1 << 61) - 1
    P = 1_000_003
    L = len(ids)
    if L < n:
        return []
    pn = pow(P, n, M)
    h = 0
    for t in ids[:n]:
        h = (h * P + t + 1) % M
    out = [h]
    for i in range(n, L):
        h = (h * P + ids[i] + 1 - (ids[i - n] + 1) * pn) % M
        out.append(h)
    return out


def gzip_ratio(text):
    import zlib
    b = text.encode()
    return len(zlib.compress(b)) / max(1, len(b))
