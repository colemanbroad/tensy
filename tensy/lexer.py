"""Indentation-aware lexer for Tensy (ASCII and Unicode spellings)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Tuple


@dataclass(frozen=True)
class Token:
    kind: str
    value: str
    line: int          # 1-based
    col: int           # 0-based
    end_col: int       # 0-based exclusive
    space_before: bool = False


KEYWORDS = {
    "if": "IF",
    "else": "ELSE",
    "assert": "ASSERT",
    "type": "TYPE",
    "to": "TO",
    "for": "FOR",
    "scan": "SCAN",
    "of": "OF",
    "with": "WITH",
    "inj": "INJ",
    "sur": "SUR",
    "bij": "BIJ",
    "and": "AND",
    "or": "OR",
    "not": "NOT",
}

UNICODE_WORDS = {
    "Σ": ("IDENT", "sum"),
    "Π": ("IDENT", "prod"),
}

UNICODE_OPS = {
    "≤": ("LE", "<="),
    "≥": ("GE", ">="),
    "≠": ("NE", "!="),
    "→": ("ARROW", "->"),
    "∧": ("AND", "and"),
    "∨": ("OR", "or"),
    "¬": ("NOT", "not"),
}

TWO_CHAR = {
    "==": "EQEQ",
    "!=": "NE",
    "<=": "LE",
    ">=": "GE",
    "->": "ARROW",
    ":=": "COLONEQ",
    "//": "FLOORDIV",
}

ONE_CHAR = {
    "(": "LPAREN",
    ")": "RPAREN",
    "[": "LBRACK",
    "]": "RBRACK",
    "{": "LBRACE",
    "}": "RBRACE",
    ",": "COMMA",
    ":": "COLON",
    ";": "SEMI",
    ".": "DOT",
    "|": "BAR",
    "&": "AMP",
    "@": "AT",
    "+": "PLUS",
    "-": "MINUS",
    "*": "STAR",
    "/": "SLASH",
    "%": "PERCENT",
    "^": "CARET",
    "=": "EQ",
    "<": "LT",
    ">": "GT",
    "_": "UNDERSCORE",
}


@dataclass
class LexError:
    line: int
    col: int
    message: str


def _is_ident_start(ch: str) -> bool:
    return ch.isalpha()


def _is_ident_cont(ch: str) -> bool:
    return ch == "_" or ch.isalnum()


def split_comment(line: str) -> Tuple[str, str]:
    idx = line.find("#")
    if idx == -1:
        return line, ""
    return line[:idx], line[idx:]


def tokenize(source: str) -> Tuple[List[Token], List[LexError]]:
    tokens: List[Token] = []
    errors: List[LexError] = []
    indents: List[int] = [0]
    bracket_depth = 0

    raw_lines = source.splitlines()
    for lineno, raw_line in enumerate(raw_lines, start=1):
        code, _ = split_comment(raw_line)
        if not code.strip():
            continue

        # Measure leading indentation (only when outside brackets).
        i = 0
        n = len(code)
        while i < n and code[i] in (" ", "\t"):
            if code[i] == "\t":
                errors.append(LexError(lineno, i, "tabs are not allowed; use spaces"))
            i += 1

        if bracket_depth == 0:
            indent = i
            if indent > indents[-1]:
                indents.append(indent)
                tokens.append(Token("INDENT", "", lineno, 0, indent))
            else:
                while indent < indents[-1]:
                    indents.pop()
                    tokens.append(Token("DEDENT", "", lineno, 0, indent))
                if indent != indents[-1]:
                    errors.append(LexError(lineno, indent, "inconsistent indentation"))

        line_tokens_start = len(tokens)
        while i < n:
            start_space = False
            while i < n and code[i] in (" ", "\t"):
                start_space = True
                i += 1
            if i >= n:
                break

            ch = code[i]
            col = i

            # Ellipsis `...`
            if code.startswith("...", i):
                tokens.append(Token("ELLIPSIS", "...", lineno, col, col + 3, start_space))
                i += 3
                continue

            # Contraction `*d` or `*{h c}`: whitespace before `*`, no whitespace after `*`.
            if ch == "*" and start_space and i + 1 < n:
                nxt = code[i + 1]
                if nxt == "{":
                    close = code.find("}", i + 2)
                    if close != -1:
                        inner = code[i + 2:close].strip()
                        tokens.append(Token("CONTRACT", inner, lineno, col, close + 1, start_space))
                        i = close + 1
                        continue
                elif _is_ident_start(nxt) and nxt not in UNICODE_WORDS:
                    j = i + 1
                    while j < n and _is_ident_cont(code[j]):
                        j += 1
                    while j < n and code[j] in ("'", '"'):
                        j += 1
                    name = code[i + 1:j]
                    if name not in KEYWORDS:
                        tokens.append(Token("CONTRACT", name, lineno, col, j, start_space))
                        i = j
                        continue

            # Unicode single-char words (Σ, Π)
            if ch in UNICODE_WORDS:
                kind, val = UNICODE_WORDS[ch]
                tokens.append(Token(kind, val, lineno, col, col + 1, start_space))
                i += 1
                continue

            # Unicode single-char operators
            if ch in UNICODE_OPS:
                kind, val = UNICODE_OPS[ch]
                tokens.append(Token(kind, val, lineno, col, col + 1, start_space))
                i += 1
                continue

            # Numbers: 123, 0.5, 1e-5, 1.5e+3 (careful not to eat `..` in `0..32`)
            if ch.isdigit():
                j = i
                while j < n and code[j].isdigit():
                    j += 1
                if j < n and code[j] == "." and (j + 1 >= n or code[j + 1] != "."):
                    j += 1
                    while j < n and code[j].isdigit():
                        j += 1
                if j < n and code[j] in ("e", "E"):
                    k = j + 1
                    if k < n and code[k] in ("+", "-"):
                        k += 1
                    if k < n and code[k].isdigit():
                        j = k
                        while j < n and code[j].isdigit():
                            j += 1
                tokens.append(Token("NUMBER", code[i:j], lineno, col, j, start_space))
                i = j
                continue

            # Identifiers and keywords (allow trailing primes `'` / `"`)
            if _is_ident_start(ch):
                j = i + 1
                while j < n and _is_ident_cont(code[j]):
                    j += 1
                while j < n and code[j] in ("'", '"'):
                    j += 1
                word = code[i:j]
                kind = KEYWORDS.get(word, "IDENT")
                tokens.append(Token(kind, word, lineno, col, j, start_space))
                i = j
                continue

            # Two-char operators
            if i + 1 < n and code[i:i + 2] in TWO_CHAR:
                op = code[i:i + 2]
                tokens.append(Token(TWO_CHAR[op], op, lineno, col, col + 2, start_space))
                i += 2
                continue

            # One-char operators & brackets
            if ch in ONE_CHAR:
                kind = ONE_CHAR[ch]
                if kind == "SEMI" and not bracket_depth:
                    kind = "NEWLINE"
                if ch in ("(", "[", "{"):
                    bracket_depth += 1
                elif ch in (")", "]", "}"):
                    bracket_depth = max(0, bracket_depth - 1)
                tokens.append(Token(kind, ch, lineno, col, col + 1, start_space))
                i += 1
                continue

            errors.append(LexError(lineno, col, f"unexpected character {ch!r}"))
            i += 1

        if bracket_depth == 0 and len(tokens) > line_tokens_start:
            tokens.append(Token("NEWLINE", "\n", lineno, n, n))

    eof_line = max(len(raw_lines), 1)
    while len(indents) > 1:
        indents.pop()
        tokens.append(Token("DEDENT", "", eof_line, 0, 0))
    tokens.append(Token("EOF", "", eof_line, 0, 0))
    return tokens, errors
