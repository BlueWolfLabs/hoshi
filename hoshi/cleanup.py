# Copyright 2026 Blue Wolf Labs. Licensed under the Hoshi License (see LICENSE).
"""Clean-up of the raw region readings: inline math in text, display formulas, OTSL tables -> HTML.
Three helpers come unchanged from mineru-vl-utils (Apache-2.0, see _vendor/mineru_vl_utils/README.md)."""
from __future__ import annotations

import re

from ._vendor.mineru_vl_utils.equation_left_right import try_match_equation_left_right
from ._vendor.mineru_vl_utils.equation_unbalanced_braces import try_fix_unbalanced_braces
from ._vendor.mineru_vl_utils.otsl2html import convert_otsl_to_html

# ---------------------------------------------------------------------------------------------------------------------
# Text regions: $...$ pairs get one space of air on each side and no padding inside
# ---------------------------------------------------------------------------------------------------------------------
def _single_dollars(s: str) -> list[int]:
    """positions of '$' that are not escaped and not part of '$$'"""
    out = []
    for i, ch in enumerate(s):
        if ch != "$":
            continue
        before = s[i - 1] if i else ""
        after = s[i + 1] if i + 1 < len(s) else ""
        if before not in ("\\", "$") and after != "$":
            out.append(i)
    return out


def tidy_inline_math(text: str) -> str:
    text = text.replace("$$", "$")
    pos = _single_dollars(text)
    if not pos or len(pos) % 2:
        return text
    parts, last = [], 0
    for a, b in zip(pos[0::2], pos[1::2]):
        parts.append(text[last:a])
        if a > 0 and not text[a - 1].isspace():
            parts.append(" ")
        parts.append("$" + text[a + 1:b].strip() + "$")
        if b + 1 < len(text) and not text[b + 1].isspace():
            parts.append(" ")
        last = b + 1
    parts.append(text[last:])
    return "".join(parts)


# ---------------------------------------------------------------------------------------------------------------------
# Display formulas
# ---------------------------------------------------------------------------------------------------------------------
_OPEN_DELIM = re.compile(r"^(\$\$)?\s*\\[\[(]\s*")
_CLOSE_DELIM = re.compile(r"\s*\\[\])]\s*(\$\$)?$")


def _strip_tex_delims(s: str) -> str:
    """drop a leading \\[ or \\( and a trailing \\] or \\) (a surrounding $$ stays)"""
    s = _OPEN_DELIM.sub(lambda m: m.group(1) or "", s)
    return _CLOSE_DELIM.sub(lambda m: m.group(1) or "", s)


_LABEL = re.compile(r"\(([A-Za-z0-9][A-Za-z0-9.\-]*)\)\s*\$\$\s*$")
_EQNO = re.compile(r"\\eqno {0,3}\Z")


def _label_outside(f: str) -> str:
    """'$$ body (3.1) $$' -> '$body$ (3.1)': an equation number written at the end leaves the display math
    (not when it follows \\eqno; the body before it must be on one line)"""
    m = _LABEL.search(f)
    if not m:
        return f
    start = m.start()
    p = start
    while p > 0 and f[p - 1].isspace():         # the whitespace run in front of the label
        p -= 1
    while p <= start:                           # shortest body whose end is not '\eqno' + up to 3 spaces
        if not _EQNO.search(f[:p]):
            break
        p += 1
    else:
        return f
    body = f[:p]
    if "\n" in body or not body.startswith("$$"):
        return f
    return "$" + body[2:].rstrip() + "$ " + m.group(0)[: m.end(1) + 1 - m.start()]


_TAG = re.compile(r"(?<!\\)tag\s*\{([^{}]*)\}(?=\s*\$\$\s*$)")


def as_display_formula(content: str) -> str:
    f = "$$" + content.replace("$", "").strip() + "$$"
    f = _label_outside(f)
    return _TAG.sub(lambda m: "\\tag{" + m.group(1) + "}", f)


ENVIRONMENTS = frozenset("""align align* aligned alignedat array bmatrix Bmatrix pmatrix vmatrix Vmatrix matrix
smallmatrix cases dcases rcases equation equation* gather gather* multline multline* split""".split())
_ENV = re.compile(r"\\(begin|end)\s*\{([^{}]+)\}")
_MATH_END = [re.compile(p) for p in (r"\$\$\s*$", r"\\\]\s*$", r"\\end\{equation\*?\}\s*$", r"\\end\{align\*?\}\s*$")]


def close_environments(f: str) -> str:
    """add missing \\end{...} for known environments: before an \\end that skips some, and at the end of the formula"""
    open_envs: list[str] = []
    out, last = [], 0
    for m in _ENV.finditer(f):
        out.append(f[last:m.start()])
        kind, env = m.group(1), m.group(2)
        if kind == "begin":
            if env in ENVIRONMENTS:
                open_envs.append(env)
        elif env in ENVIRONMENTS and env in open_envs:
            while open_envs[-1] != env:
                out.append("\\end{" + open_envs.pop() + "}")
            open_envs.pop()
        out.append(m.group(0))
        last = m.end()
    out.append(f[last:])
    f = "".join(out)
    if not open_envs:
        return f
    missing = "".join("\\end{" + e + "}" for e in reversed(open_envs))
    for pat in _MATH_END:
        m = pat.search(f)
        if m:
            return f[:m.start()] + missing + f[m.start():]
    return f + missing


# symbols the model sometimes writes as Unicode -> LaTeX command (+ one space)
_SYMBOLS = {
    "≥": "geq", "≤": "leq", "≠": "neq", "≈": "approx", "≡": "equiv", "∼": "sim", "≃": "simeq", "≅": "cong", "∝": "propto",
    "≪": "ll", "≫": "gg", "≺": "prec", "≻": "succ", "≼": "preceq", "≽": "succeq", "×": "times", "÷": "div", "±": "pm",
    "∓": "mp", "·": "cdot", "∗": "ast", "⋆": "star", "∘": "circ", "•": "bullet", "⋄": "diamond", "∈": "in", "∉": "notin",
    "∋": "ni", "⊂": "subset", "⊃": "supset", "⊆": "subseteq", "⊇": "supseteq", "∪": "cup", "∩": "cap", "∅": "varnothing",
    "∀": "forall", "∃": "exists", "¬": "neg", "∧": "wedge", "∨": "vee", "∴": "therefore", "∵": "because",
    "→": "rightarrow", "←": "leftarrow", "↔": "leftrightarrow", "⇒": "Rightarrow", "⇐": "Leftarrow",
    "⇔": "Leftrightarrow", "↦": "mapsto", "↪": "hookrightarrow", "∞": "infty", "∂": "partial", "∇": "nabla",
    "∠": "angle", "△": "triangle", "□": "square", "⊥": "perp", "∥": "parallel", "′": "prime", "°": "degree", "∑": "sum",
    "∏": "prod", "∐": "coprod", "∫": "int", "∮": "oint", "α": "alpha", "β": "beta", "γ": "gamma", "δ": "delta",
    "ε": "epsilon", "ϵ": "varepsilon", "ζ": "zeta", "η": "eta", "θ": "theta", "ϑ": "vartheta", "ι": "iota", "κ": "kappa",
    "λ": "lambda", "μ": "mu", "ν": "nu", "ξ": "xi", "π": "pi", "ϖ": "varpi", "ρ": "rho", "ϱ": "varrho", "σ": "sigma",
    "ς": "varsigma", "τ": "tau", "υ": "upsilon", "φ": "phi", "ϕ": "varphi", "χ": "chi", "ψ": "psi", "ω": "omega",
    "Γ": "Gamma", "Δ": "Delta", "Θ": "Theta", "Λ": "Lambda", "Ξ": "Xi", "Π": "Pi", "Σ": "Sigma", "Υ": "Upsilon",
    "Φ": "Phi", "Ψ": "Psi", "Ω": "Omega", "ℵ": "aleph", "ℏ": "hbar", "ℓ": "ell", "ℜ": "Re", "ℑ": "Im", "℘": "wp",
    "℧": "mho", "©": "copyright", "®": "registered", "†": "dagger", "‡": "ddagger",
}
_SYMBOL_TABLE = str.maketrans({k: "\\" + v + " " for k, v in _SYMBOLS.items()})
_PERCENT = re.compile(r"(?<!\\)%")


def tidy_formula(content: str) -> str:
    f = _strip_tex_delims(content)
    f = as_display_formula(f)
    f = close_environments(f)
    f = f.translate(_SYMBOL_TABLE)
    f = try_match_equation_left_right(f)
    f = try_fix_unbalanced_braces(f)
    return _PERCENT.sub(r"\\%", f)


# ---------------------------------------------------------------------------------------------------------------------
# Tables
# ---------------------------------------------------------------------------------------------------------------------
def otsl_to_html(content: str) -> str:
    h = convert_otsl_to_html(content)
    for tag in ("<html>", "</html>", "<body>", "</body>", "<thead>", "</thead>"):
        h = h.replace(tag, "")
    return h.replace("<table>", '<table border="1">')


# ---------------------------------------------------------------------------------------------------------------------
def clean_regions(regions: list) -> list:
    """clean each reading by its kind; equation_block regions are dropped. A step that fails leaves the reading as it
    was."""
    for r in regions:
        if not r.text:
            continue
        try:
            if r.label == "equation":
                r.text = tidy_formula(r.text)
            elif r.label == "text":
                r.text = tidy_inline_math(r.text)
            elif r.label == "table":
                r.text = otsl_to_html(r.text)
        except Exception:  # noqa: BLE001
            pass
    return [r for r in regions if r.label != "equation_block"]
