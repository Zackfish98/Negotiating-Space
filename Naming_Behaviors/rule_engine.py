"""Rule evaluation shared by 7.1, 7.3, 8.0, 9.0 and the tests (imported, never run).

A behavior's rules.json is read as written; nothing here edits it. Three pieces:

    score(x, op, value, tolerance)   one condition, 0-1 (None = unknown)
    evaluate(rule, values)           conditions + exclusions -> status and confidence
    parse_when(text, ...)            a confusion's or flag's `when` text -> an expression,
                                     or Unparsed (the text is then listed, never guessed)

Unknown values (NaN, None: features the registry reports as not available) follow
three-valued logic: a comparison with an unknown is unknown, `and` is False if any side is
False, `or` is True if any side is True, otherwise unknown. An expression that comes out
unknown doesn't fire.
"""
import math
import re

import numpy as np

PASS_CONFIDENCE = 0.5  # a result "passes" (the behavior's own name in a `when`) at or above this
OK_STATUSES = ("evaluated",)


# ---------------------------------------------------------------- values
def is_unknown(x):
    if x is None:
        return True
    if isinstance(x, str):
        return x.strip().lower() in ("", "nan", "none_available")
    try:
        return bool(np.isnan(x))
    except (TypeError, ValueError):
        return False


def _as_bool(x):
    if isinstance(x, str):
        return x.strip().lower() in ("true", "1", "yes")
    return bool(x)


def _same(x, v):
    """Equality that treats True / 1.0 / "True" alike and compares categories as text."""
    if isinstance(v, bool) or isinstance(x, (bool, np.bool_)):
        return _as_bool(x) == _as_bool(v)
    if isinstance(v, str) or isinstance(x, str):
        return str(x).strip().lower() == str(v).strip().lower()
    return float(x) == float(v)


# ---------------------------------------------------------------- one condition
def score(x, op, v, t=0):
    """0-1 score of value x against a condition; None if x is unknown.

    Tolerance fades linearly outside the threshold: at `t` beyond it the score is 0.
    `between` uses both edges. A list value with == means "any of"."""
    if is_unknown(x):
        return None
    t = t or 0
    if op in ("==", "!="):
        hit = any(_same(x, u) for u in v) if isinstance(v, (list, tuple)) else _same(x, v)
        return float(hit) if op == "==" else float(not hit)
    x = float(x)

    def above(lo):  # 1 at/above lo, fades to 0 over t below it
        if x >= lo:
            return 1.0
        return max(0.0, 1 - (lo - x) / t) if t > 0 else 0.0

    def below(hi):
        if x <= hi:
            return 1.0
        return max(0.0, 1 - (x - hi) / t) if t > 0 else 0.0

    if op in (">", ">="):
        return above(float(v))
    if op in ("<", "<="):
        return below(float(v))
    if op == "between":
        return min(above(float(v[0])), below(float(v[1])))
    if op == "in":
        return score(x, "==", v)
    raise ValueError(f"unknown op {op!r}")


def cond_score(c, values):
    """(score, route, cap) of one condition. If the condition's feature is unknown and it has a
    `fallback` whose feature is known, the fallback's score stands in: route
    "fallback:<feature>", cap = the fallback's confidence_cap. Both unknown -> (None, "primary", None)."""
    s = score(values.get(c["feature"]), c["op"], c["value"], c.get("tolerance", 0))
    fb = c.get("fallback")
    if s is None and fb:
        s2 = score(values.get(fb["feature"]), fb["op"], fb["value"], fb.get("tolerance", 0))
        if s2 is not None:
            return s2, f"fallback:{fb['feature']}", fb.get("confidence_cap")
    return s, "primary", None


# ---------------------------------------------------------------- one result
def evaluate(rule, values):
    """Status and confidence of one result (a track, window or episode) from its feature values.

    Exclusions veto first (an exclusion on an unknown feature doesn't fire). Then: any
    required condition unknown -> cannot_evaluate. Otherwise req = min(required),
    sup = mean(supporting, unknown counted as 0.5), confidence = req * ((1 - w) + w * sup).
    A condition's `fallback` stands in when its own feature is unknown (cond_score); confidence
    is then capped at the fallback's confidence_cap, and route says which fallback was used."""
    out = {"scores": {}, "missing_features": [], "excluded_by": None}
    routes, caps = [], []
    for c in rule.get("conditions", []):
        s, route, cap = cond_score(c, values)
        out["scores"][c["feature"]] = s
        if route != "primary":
            routes.append(route)
            if cap is not None:
                caps.append(float(cap))
    out["route"] = ";".join(routes) if routes else "primary"
    for e in rule.get("exclusions", []):
        s = score(values.get(e["feature"]), e["op"], e["value"], 0)
        if s is not None and s >= 1.0:
            out["excluded_by"] = e["feature"]
            break
    req = [(c["feature"], out["scores"][c["feature"]]) for c in rule["conditions"] if c["role"] == "required"]
    sup = [(c["feature"], out["scores"][c["feature"]]) for c in rule["conditions"] if c["role"] == "supporting"]
    out["missing_features"] = [f for f, s in req + sup if s is None]
    out["partial"] = bool(out["missing_features"])
    w = float(rule.get("confidence", {}).get("supporting_weight", 0.5))
    sup_vals = [0.5 if s is None else s for _, s in sup]
    out["sup_score"] = sum(sup_vals) / len(sup_vals) if sup_vals else 1.0
    if any(s is None for _, s in req):
        out.update(status="cannot_evaluate", confidence=math.nan, req_score=math.nan)
    else:
        out["req_score"] = min(s for _, s in req) if req else 1.0
        out["confidence"] = out["req_score"] * ((1 - w) + w * out["sup_score"])
        if caps:
            out["confidence"] = min(out["confidence"], min(caps))
        out["status"] = "evaluated"
    if out["excluded_by"]:
        out.update(status="excluded", confidence=0.0)
    return out


def passes(result):
    return result["status"] in OK_STATUSES and not is_unknown(result["confidence"]) and result["confidence"] >= PASS_CONFIDENCE


# ---------------------------------------------------------------- `when` expressions
class Unparsed(Exception):
    pass


_TOKEN = re.compile(r"\s*(?:(?P<num>-?\d+(?:\.\d+)?)|(?P<op><=|>=|==|!=|<|>)|(?P<p>[()\[\],])|(?P<name>[A-Za-z_][A-Za-z0-9_]*))")
ALIASES = {"duration": "posture_duration"}


def _tokens(text):
    pos, out = 0, []
    text = text.strip()
    while pos < len(text):
        m = _TOKEN.match(text, pos)
        if not m or m.end() == pos:
            raise Unparsed(f"can't read {text[pos:]!r}")
        kind = m.lastgroup
        val = m.group(kind)
        out.append((kind, float(val) if kind == "num" else val))
        pos = m.end()
        while pos < len(text) and text[pos].isspace():
            pos += 1
    return out


def _and3(a, b):
    if a is False or b is False:
        return False
    if a is None or b is None:
        return None
    return True


def _or3(a, b):
    if a is True or b is True:
        return True
    if a is None or b is None:
        return None
    return False


class Expr:
    """Parsed `when` expression. ev(env) -> True / False / None (unknown).

    env: {"values": {feature: value}, "self": bool (this result passes),
          "windows": [(t_start, t_end, {feature: value}), ...] for `for >= N s`}"""

    def __init__(self, node, text):
        self.node, self.text = node, text

    def ev(self, env):
        return _ev(self.node, env)


def _ev(n, env, values=None):
    values = env["values"] if values is None else values
    k = n[0]
    if k == "and":
        return _and3(_ev(n[1], env, values), _ev(n[2], env, values))
    if k == "or":
        return _or3(_ev(n[1], env, values), _ev(n[2], env, values))
    if k == "not":
        v = _ev(n[1], env, values)
        return None if v is None else not v
    if k == "self":
        return bool(env.get("self"))
    if k == "boolfeat":
        x = values.get(n[1])
        return None if is_unknown(x) else _as_bool(x)
    if k == "lit":
        return bool(n[1])
    if k == "cmp":
        _, a, op, b = n
        x, y = _operand(a, values), _operand(b, values)
        if is_unknown(x) or (not isinstance(y, list) and is_unknown(y)):
            return None
        if op in ("==", "!="):
            return score(x, op, y) == 1.0
        # expressions compare exactly (strict < and > stay strict); tolerance belongs to conditions
        x, y = float(x), float(y)
        return {"<": x < y, "<=": x <= y, ">": x > y, ">=": x >= y}[op]
    if k == "between":
        _, a, lo, hi = n
        x, l, h = _operand(a, values), _operand(lo, values), _operand(hi, values)
        if any(is_unknown(v) for v in (x, l, h)):
            return None
        return float(l) <= float(x) <= float(h)
    if k == "in":
        x = _operand(n[1], values)
        return None if is_unknown(x) else score(x, "==", n[2]) == 1.0
    if k == "for":
        _, inner, secs = n
        wins = env.get("windows")
        if not wins:  # no windows (a whole-track result): the expression must hold over the result itself
            v = _ev(inner, env, values)
            dur = values.get("posture_duration")
            if v is None or is_unknown(dur):
                return None if v is not False else False
            return bool(v and float(dur) >= secs)
        best, run_start, run_end, saw_unknown = 0.0, None, None, False
        for ts, te, wv in wins:
            v = _ev(inner, env, {**values, **wv})
            if v is True:
                run_start = ts if run_start is None else run_start
                run_end = te
                best = max(best, run_end - run_start)
            else:
                saw_unknown |= v is None
                run_start = None
        if best >= secs:
            return True
        return None if saw_unknown else False
    raise ValueError(k)


def _operand(a, values):
    if a[0] == "feat":
        return values.get(a[1])
    return a[1]  # literal


def parse_when(text, features, self_name):
    """Parse a `when` text into an Expr, or raise Unparsed.

    Understood: comparisons (< <= > >= == !=), and / or / not, parentheses,
    `X between A and B`, `X in [a, b]`, true / false, the behavior's own name (this result
    passes), `duration` = posture_duration, a trailing `for >= N s` (holds continuously for
    at least N s). A bare word is a category value only on the right of == / != or inside
    [ ]; anywhere else an unrecognised word makes the whole text unparsed."""
    toks = _tokens(text)
    feats = set(features)
    i = [0]

    def peek(o=0):
        j = i[0] + o
        return toks[j] if j < len(toks) else (None, None)

    def take(kind=None, val=None):
        t = peek()
        if t[0] is None or (kind and t[0] != kind) or (val is not None and t[1] != val):
            raise Unparsed(f"expected {val or kind} at {' '.join(str(v) for _, v in toks[i[0]:]) or 'end'!r}")
        i[0] += 1
        return t

    def name_of(v):
        return ALIASES.get(v, v)

    def operand(rhs=False):
        kind, v = peek()
        if kind == "num":
            take()
            return ("lit", v)
        if kind == "name":
            take()
            if v in ("true", "false"):
                return ("lit", v == "true")
            if name_of(v) in feats:
                return ("feat", name_of(v))
            if rhs:
                return ("lit", v)  # category value, e.g. none, furniture
            raise Unparsed(f"unknown word {v!r}")
        raise Unparsed(f"expected a value at {v!r}")

    def listval():
        take("p", "[")
        items = []
        while True:
            kind, v = peek()
            if kind == "num":
                items.append(v)
            elif kind == "name":
                items.append(v == "true" if v in ("true", "false") else v)
            else:
                raise Unparsed(f"bad list item {v!r}")
            take()
            if peek() == ("p", ","):
                take()
                continue
            take("p", "]")
            return items

    def atom():
        kind, v = peek()
        if (kind, v) == ("p", "("):
            take()
            e = expr()
            take("p", ")")
            return e
        if kind == "name" and v == "not":
            take()
            return ("not", atom())
        if kind == "name" and v == self_name and peek(1)[0] not in ("op",) and peek(1)[1] not in ("between", "in"):
            take()
            return ("self",)
        if kind == "name" and v in ("true", "false") and peek(1)[0] != "op":
            take()
            return ("lit", v == "true")
        left = operand()
        kind, v = peek()
        if kind == "op":
            take()
            if peek() == ("p", "["):
                return ("in", left, listval()) if v == "==" else ("not", ("in", left, listval()))
            return ("cmp", left, v, operand(rhs=v in ("==", "!=")))
        if (kind, v) == ("name", "between"):
            take()
            lo = operand()
            take("name", "and")
            return ("between", left, lo, operand())
        if (kind, v) == ("name", "in"):
            take()
            return ("in", left, listval())
        if left[0] == "feat":  # a bare boolean feature, e.g. enters_site
            return ("boolfeat", left[1])
        raise Unparsed("expected a comparison")

    def conj():
        e = atom()
        while peek() == ("name", "and"):
            take()
            e = ("and", e, atom())
        return e

    def expr():
        e = conj()
        while peek() == ("name", "or"):
            take()
            e = ("or", e, conj())
        return e

    node = expr()
    if peek() == ("name", "for"):
        take()
        kind, op = take("op")
        if op not in (">=", ">"):
            raise Unparsed("`for` needs >= N s")
        secs = take("num")[1]
        take("name", "s")
        node = ("for", node, secs)
    if peek()[0] is not None:
        raise Unparsed(f"unexpected {' '.join(str(v) for _, v in toks[i[0]:])!r}")
    return Expr(node, text)


def expression_features(expr):
    """Feature names an Expr reads (for computing them)."""
    out = set()

    def walk(n):
        if isinstance(n, tuple):
            if n and n[0] in ("feat", "boolfeat"):
                out.add(n[1])
            for c in n[1:]:
                walk(c)

    walk(expr.node)
    return out
