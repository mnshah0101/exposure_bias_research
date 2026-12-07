"""Answer extraction + equivalence."""
import re
from functools import lru_cache

from .common import THINK_END
from .data import last_boxed

try:
    from math_verify import parse, verify
    from math_verify import LatexExtractionConfig, ExprExtractionConfig
    HAVE_MV = True
except Exception:  # pragma: no cover
    HAVE_MV = False


def split_think(text):
    """Return (thinking, answer_segment, closed)."""
    if THINK_END in text:
        t, a = text.split(THINK_END, 1)
        return t, a, True
    return text, "", False


def extract_answer(text):
    """Final answer: last \\boxed{} in answer segment; else last boxed anywhere (unclosed case)."""
    t, a, closed = split_think(text)
    b = last_boxed(a) if closed else None
    if b is None:
        b = last_boxed(text)
    return b


def _norm(s):
    s = s.strip().strip("$").replace("\\!", "").replace(",", "").replace(" ", "")
    s = re.sub(r"\\text\{(.*?)\}", r"\1", s)
    s = s.replace("\\dfrac", "\\frac").replace("\\tfrac", "\\frac").replace("^\\circ", "").replace("^{\\circ}", "")
    s = s.rstrip(".")
    return s


@lru_cache(maxsize=200000)
def is_equiv(pred, gold):
    if pred is None:
        return False
    if _norm(pred) == _norm(gold):
        return True
    try:  # numeric
        return abs(float(_norm(pred)) - float(_norm(gold))) < 1e-6
    except Exception:
        pass
    if HAVE_MV:
        try:
            g = parse("$" + gold + "$", extraction_config=[LatexExtractionConfig(), ExprExtractionConfig()])
            p = parse("$" + pred + "$", extraction_config=[LatexExtractionConfig(), ExprExtractionConfig()])
            if g and p:
                return bool(verify(g, p))
        except Exception:
            return False
    return False


def grade(text, gold):
    pred = extract_answer(text)
    return pred, is_equiv(pred, gold)
