"""agtype text parsing and literal construction for Apache AGE.

AGE's ``cypher()`` returns results as *text* in agtype form. agtype is a
JSON superset: values may carry a trailing ``::vertex`` / ``::edge`` /
``::path`` type suffix, a ``::numeric`` precision suffix on numbers
(user-cast via ``to_numeric()`` — parsed to ``Decimal``), and may
contain the bare tokens ``inf`` / ``-inf`` / ``nan``.

Values WRITTEN are JSON-serializable by construction (cognee DataPoints),
so the risky direction is reads: the parser here is deliberately tolerant.
"""

import json
import re
from decimal import Decimal, InvalidOperation

_TYPE_SUFFIX_RE = re.compile(r"\s*::(?:vertex|edge)\s*$")
_TYPE_SUFFIX_WITH_KIND_RE = re.compile(r"\s*::(vertex|edge|path)\s*$")
_NUMERIC_SUFFIX = "::numeric"
_WORD_RE = re.compile(r"[A-Za-z_]+")


def _substitute_bare_constants(text: str) -> str:
    """Rewrite bare ``inf``/``-inf``/``nan`` tokens to the constants
    ``json.loads`` accepts (``Infinity``/``-Infinity``/``NaN``).

    Only tokens OUTSIDE JSON strings are rewritten — a quoted value
    ``"inf"`` must survive intact.
    """
    out: list[str] = []
    in_string = False
    escaped = False
    i = 0
    n = len(text)
    while i < n:
        ch = text[i]
        if in_string:
            out.append(ch)
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == '"':
                in_string = False
            i += 1
            continue
        if ch == '"':
            in_string = True
            out.append(ch)
            i += 1
            continue
        if ch.isalpha() or ch == "_":
            match = _WORD_RE.match(text, i)
            if match is None:  # unreachable: a word char was matched above
                out.append(ch)
                i += 1
                continue
            word = match.group(0)
            end = match.end()
            is_token = (
                word in ("inf", "nan")
                and (end >= n or not (text[end].isalnum() or text[end] == "_"))
            )
            if is_token:
                if word == "nan":
                    out.append("NaN")
                elif out and out[-1] == "-" and i > 0 and text[i - 1] == "-":
                    # the minus sign was already emitted — fold it in
                    out.pop()
                    out.append("-Infinity")
                else:
                    out.append("Infinity")
                i = end
                continue
        out.append(ch)
        i += 1
    return "".join(out)


_NUMERIC_PLACEHOLDER = "\x01D"  # marks a ::numeric literal after JSON parse
_NUM_CHARS = set("0123456789.eE+-")


def _strip_numeric_suffix(text: str) -> str:
    """Rewrite ``<number>::numeric`` (outside JSON strings) to a quoted
    placeholder that survives ``json.loads``; ``_unwrap_decimals`` turns
    it back into a ``Decimal``.

    AGE emits ``::numeric`` for user-cast numeric values (``to_numeric()``)
    at any depth, so this runs as a text pass like the bare inf/nan
    rewriter. If no numeric literal precedes the suffix, the text is left
    untouched (json parsing will then fail with a clear error).
    """
    out: list[str] = []
    in_string = False
    escaped = False
    i = 0
    n = len(text)
    while i < n:
        ch = text[i]
        if in_string:
            out.append(ch)
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == '"':
                in_string = False
            i += 1
            continue
        if ch == '"':
            in_string = True
            out.append(ch)
            i += 1
            continue
        if (
            ch == ":"
            and text[i : i + 9] == "::numeric"
            and (i + 9 >= n or not (text[i + 9].isalnum() or text[i + 9] == "_"))
        ):
            j = len(out)
            while j > 0 and out[j - 1] in _NUM_CHARS:
                j -= 1
            number = "".join(out[j:])
            if number and _valid_number(number):
                del out[j:]
                out.append(json.dumps(_NUMERIC_PLACEHOLDER + number))
            i += 9
            continue
        out.append(ch)
        i += 1
    return "".join(out)


def _valid_number(number: str) -> bool:
    try:
        Decimal(number)
    except InvalidOperation:
        return False
    return True


def _unwrap_decimals(value):
    """Replace placeholder strings produced by ``_strip_numeric_suffix``
    with ``Decimal`` values, recursively."""
    if isinstance(value, str):
        if value.startswith(_NUMERIC_PLACEHOLDER):
            return Decimal(value[len(_NUMERIC_PLACEHOLDER) :])
        return value
    if isinstance(value, dict):
        return {k: _unwrap_decimals(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_unwrap_decimals(v) for v in value]
    return value


def _parse_path(body: str) -> list:
    """Parse the element list of a ``::path`` value.

    ``body`` is the text between the outer brackets: vertex/edge agtype
    objects separated by top-level commas. Each object is JSON except for
    its trailing ``::vertex`` / ``::edge`` suffix, which
    ``_parse_text`` handles per element. The split is string-context
    aware so braces and commas inside string values stay intact.
    """
    body = body.strip()
    if not (body.startswith("[") and body.endswith("]")):
        raise ValueError(f"Unparseable agtype path: {body[:200]!r}")
    inner = body[1:-1]
    elements: list[str] = []
    buf: list[str] = []
    depth = 0
    in_string = False
    escaped = False
    for ch in inner:
        if in_string:
            buf.append(ch)
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == '"':
                in_string = False
            continue
        if ch == '"':
            in_string = True
            buf.append(ch)
            continue
        if ch in "[{":
            depth += 1
        elif ch in "]}":
            depth -= 1
        if ch == "," and depth == 0:
            elements.append("".join(buf).strip())
            buf = []
            continue
        buf.append(ch)
    tail = "".join(buf).strip()
    if tail:
        elements.append(tail)
    return [_parse_text(element) for element in elements]


def _parse_text(text: str):
    """Parse agtype text to a Python value."""
    value = text.strip()
    if value.endswith(_NUMERIC_SUFFIX):
        # AGE emits ::numeric for user-cast numeric values (to_numeric());
        # keep the full precision, exactly like the reference driver.
        number = value[: -len(_NUMERIC_SUFFIX)].strip()
        if number[:1] in "{[":
            raise ValueError(f"Unparseable agtype numeric: {value[:200]!r}")
        try:
            return Decimal(number)
        except InvalidOperation as exc:
            raise ValueError(f"Unparseable agtype numeric: {value[:200]!r}") from exc
    suffix = _TYPE_SUFFIX_WITH_KIND_RE.search(value)
    if suffix is not None and suffix.group(1) == "path":
        return _parse_path(value[: suffix.start()])
    stripped = _TYPE_SUFFIX_RE.sub("", value)
    try:
        parsed = json.loads(_strip_numeric_suffix(_substitute_bare_constants(stripped)))
    except json.JSONDecodeError as exc:
        raise ValueError(f"Unparseable agtype value: {value[:200]!r}") from exc
    return _unwrap_decimals(parsed)


def agtype_to_python(raw) -> object:
    """Convert agtype text (or an already-decoded value) to Python.

    ``str``/``bytes`` input is parsed as agtype; dict/list/numeric/bool
    input passes through; ``None`` stays ``None``.
    """
    if raw is None:
        return None
    if isinstance(raw, str):
        return _parse_text(raw)
    if isinstance(raw, (bytes, bytearray)):
        return _parse_text(raw.decode("utf-8"))
    return raw


def _properties_of(raw) -> dict:
    """Extract the ``properties`` map of a vertex/edge agtype value."""
    value = agtype_to_python(raw)
    if isinstance(value, dict):
        props = value.get("properties")
        if isinstance(props, dict):
            return props
    return {}


def parse_node(raw) -> dict:
    """Vertex agtype text -> its ``properties`` dict (``{}`` if absent)."""
    return _properties_of(raw)


def parse_edge(raw) -> dict:
    """Edge agtype text -> its ``properties`` dict (``{}`` if absent)."""
    return _properties_of(raw)


def to_agtype_literal(value) -> str:
    """Render a Python value as an agtype literal for inlining.

    AGE's ``cypher()`` does not support map parameter binding, so values
    are inlined — compact JSON with ``ensure_ascii=False`` (Postgres is
    UTF-8; keeps unicode readable). Raises ``TypeError`` for values that
    are not JSON-serializable (they would corrupt the query otherwise).
    """
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))
