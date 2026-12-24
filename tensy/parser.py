"""Recursive-descent parser for Tensy with error recovery."""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Tuple

from . import ast as A
from .lexer import LexError, Token, tokenize

PREDICATE_REDUCTIONS = {"any", "all"}
INDEX_REDUCTIONS = {"argmin", "argmax"}
PRIMITIVE_REDUCTIONS = {"sum", "prod", "mean", "max", "min"} | PREDICATE_REDUCTIONS | INDEX_REDUCTIONS
REDUCTION_OPS = PRIMITIVE_REDUCTIONS | {"lse", "var"}
REDUCTION_SPACE = "put a space before '('. A reduction covers the whole product after it, as in sum{i} (x + y) * z"


@dataclass
class ParseError:
    line: int
    col: int
    message: str


class _SyntaxAbort(Exception):
    pass


class Parser:
    def __init__(self, tokens: List[Token], path: str, lines: List[str]):
        self.tokens = tokens
        self.path = path
        self.lines = lines
        self.pos = 0
        self.field_labels = {}
        self.axis_reads = {}
        self.contextual_keywords = set()
        self.errors: List[ParseError] = []

    # ---- token helpers ----

    def cur(self) -> Token:
        return self.tokens[self.pos]

    def peek(self, offset: int = 1) -> Token:
        idx = min(self.pos + offset, len(self.tokens) - 1)
        return self.tokens[idx]

    def at(self, *kinds: str) -> bool:
        return self.cur().kind in kinds

    def eat(self, kind: str, msg: Optional[str] = None) -> Token:
        tok = self.cur()
        if tok.kind != kind:
            self.error(tok, msg or f"expected {kind}, got {tok.kind} ({tok.value!r})")
            raise _SyntaxAbort()
        self.pos += 1
        return tok

    def match(self, *kinds: str) -> Optional[Token]:
        if self.cur().kind in kinds:
            tok = self.cur()
            self.pos += 1
            return tok
        return None

    def error(self, tok: Token | A.Span, msg: str) -> None:
        self.errors.append(ParseError(tok.line, tok.col, msg))

    def span_from(self, start: Token, end: Optional[Token] = None) -> A.Span:
        e = end or self.tokens[max(self.pos - 1, 0)]
        return A.Span(start.line, start.col, e.line, e.end_col)

    def skip_newlines(self) -> None:
        while self.match("NEWLINE"):
            pass

    def sync_line(self) -> None:
        """Recover to the start of the next statement."""
        while not self.at("NEWLINE", "DEDENT", "EOF"):
            self.pos += 1
        self.match("NEWLINE")

    # ---- top-level ----

    def parse_program(self) -> A.Program:
        stmts: List[A.Stmt] = []
        self.skip_newlines()
        while not self.at("EOF"):
            if self.match("DEDENT"):
                continue
            try:
                stmt = self.parse_stmt()
                if stmt is not None:
                    stmts.append(stmt)
                if not self.at("EOF", "DEDENT"):
                    prev = self.tokens[max(self.pos - 1, 0)]
                    if prev.kind == "DEDENT":
                        pass
                    elif self.at("NEWLINE"):
                        self.skip_newlines()
                    else:
                        self.error(self.cur(), f"unexpected token {self.cur().value!r} at end of statement")
                        self.sync_line()
            except _SyntaxAbort:
                self.sync_line()
            self.skip_newlines()
        identifiers = []
        for token in self.tokens:
            if token.kind == "IDENT" and token not in self.contextual_keywords:
                identifiers.append(token)
            elif token.kind == "CONTRACT":
                # The lexer groups *i and *{i j} into one operator token.
                col = token.col + 1
                for axis in token.value.split():
                    col = self.lines[token.line - 1].index(axis, col)
                    identifiers.append(Token("IDENT", axis, token.line, col, col + len(axis)))
                    col += len(axis)
        return A.Program(self.path, stmts, self.lines, axis_reads=self.axis_reads,
                         identifiers=identifiers,
                         field_labels=self.field_labels)

    # ---- statements ----

    def parse_stmt(self) -> Optional[A.Stmt]:
        tok = self.cur()
        if tok.kind == "TYPE":
            return self.parse_type_def()
        if tok.kind == "ASSERT":
            return self.parse_assert()
        if tok.kind == "IDENT":
            if tok.value == "log" and self.peek(1).kind == "IDENT" and self.peek(1).space_before:
                return self.parse_log_stmt()
            if self._looks_like_func_def():
                return self.parse_func_def()
            if self._looks_like_alias_def():
                return self.parse_alias_def()
            if self._looks_like_type_decl():
                decl = self.parse_type_decl()
                ty = decl.type_expr
                if self.match("EQ"):
                    if len(decl.names) != 1 or not isinstance(ty.elem, str):
                        self.error(tok, "expected a single typed binding")
                    if self.match("LBRACK"):
                        value = []
                        while not self.at("RBRACK", "EOF"):
                            sign = "-" if self.match("MINUS") else ""
                            value.append(sign + self.eat("NUMBER", "expected numeric literal").value)
                            if not self.match("COMMA") and not self.at("RBRACK") and not self.cur().space_before:
                                self.error(self.cur(), "expected a space or comma")
                        self.eat("RBRACK")
                    else:
                        value = self.parse_expr()
                    return A.AssignStmt(self.span_from(tok), A.Name(self.span_from(tok, tok), tok.value),
                                        A.Typed(self.span_from(tok), ty, value))
                return decl
        # Otherwise expression or assignment `lhs = expr`
        start = self.cur()
        lhs = self.parse_expr_list()
        if self.match("EQ"):
            if isinstance(lhs, A.SizeExpr):
                self.error(start, "assign to the length name directly")
            val = self.parse_expr_list()
            return A.AssignStmt(self.span_from(start), lhs, val)
        return A.ExprStmt(lhs.span, lhs)

    def _looks_like_alias_def(self) -> bool:
        return self.peek(0).kind == "IDENT" and self.peek(1).kind == "COLONEQ"

    def _looks_like_type_decl(self) -> bool:
        # `x : Type` or `x y z : Type`
        k = 0
        while self.peek(k).kind == "IDENT":
            k += 1
        return k >= 1 and self.peek(k).kind == "COLON"

    def _looks_like_func_def(self) -> bool:
        # `name(...) [-> ret] =`
        if self.peek(0).kind != "IDENT" or self.peek(1).kind != "LPAREN":
            return False
        depth = 0
        k = 1
        while True:
            t = self.peek(k)
            if t.kind in ("EOF", "NEWLINE"):
                return False
            if t.kind == "LPAREN":
                depth += 1
            elif t.kind == "RPAREN":
                depth -= 1
                if depth == 0:
                    k += 1
                    break
            k += 1
        # Optional `-> return_type` before `=` (1-liner) or `NEWLINE INDENT` (block)
        if self.peek(k).kind == "ARROW":
            k += 1
            bdepth = 0
            while True:
                t = self.peek(k)
                if t.kind == "EOF":
                    return False
                if t.kind in ("LBRACK", "LPAREN", "LBRACE"):
                    bdepth += 1
                elif t.kind in ("RBRACK", "RPAREN", "RBRACE"):
                    bdepth -= 1
                elif bdepth == 0 and t.kind == "EQ":
                    return True
                elif bdepth == 0 and t.kind == "NEWLINE":
                    j = k + 1
                    while self.peek(j).kind == "NEWLINE":
                        j += 1
                    return self.peek(j).kind == "INDENT"
                k += 1
        if self.peek(k).kind == "EQ":
            return True
        if self.peek(k).kind == "NEWLINE":
            j = k + 1
            while self.peek(j).kind == "NEWLINE":
                j += 1
            return self.peek(j).kind == "INDENT"
        return False

    def parse_type_def(self) -> A.TypeDef:
        start = self.eat("TYPE")
        name_tok = self.eat("IDENT", "expected type name after 'type'")
        if self.at("IDENT"):
            base = self.eat("IDENT")
            return A.TypeDef(self.span_from(start), name_tok.value, [], base.value)
        self.eat("NEWLINE", "expected newline after type header")
        self.skip_newlines()
        self.eat("INDENT", "expected indented block for type fields")
        fields: List[A.TypeDecl] = []
        while not self.at("DEDENT", "EOF"):
            try:
                fields.append(self.parse_type_decl())
                if not self.at("DEDENT", "EOF"):
                    self.eat("NEWLINE")
            except _SyntaxAbort:
                self.sync_line()
            self.skip_newlines()
        self.match("DEDENT")
        if fields:
            end_sp = fields[-1].span
            span = A.Span(start.line, start.col, end_sp.end_line, end_sp.end_col)
        else:
            span = self.span_from(start)
        return A.TypeDef(span, name_tok.value, fields)

    def parse_type_decl(self) -> A.TypeDecl:
        start = self.cur()
        names: List[str] = []
        while self.at("IDENT"):
            names.append(self.eat("IDENT").value)
        self.eat("COLON")
        ty = self.parse_type_expr()
        return A.TypeDecl(self.span_from(start), names, ty)

    def parse_alias_def(self) -> A.AliasDef:
        start = self.eat("IDENT")
        self.eat("COLONEQ")
        if self.at("LBRACK"):
            target = self.parse_type_expr()
        else:
            target = self.parse_expr()
        return A.AliasDef(self.span_from(start), start.value, target)

    def parse_assert(self) -> A.AssertStmt:
        start = self.eat("ASSERT")
        expr = self.parse_expr()
        return A.AssertStmt(self.span_from(start), expr)

    def _has_else_after_if(self) -> bool:
        """True if the `if` at cur() has a matching `else` at depth 0 on the same line."""
        depth = 0
        k = 1
        while True:
            t = self.peek(k)
            if t.kind in ("EOF", "NEWLINE", "DEDENT"):
                return False
            if t.kind in ("LPAREN", "LBRACK", "LBRACE"):
                depth += 1
            elif t.kind in ("RPAREN", "RBRACK", "RBRACE"):
                depth = max(0, depth - 1)
            elif depth == 0 and t.kind == "ELSE":
                return True
            k += 1

    def parse_log_stmt(self) -> A.LogStmt:
        start = self.eat("IDENT")  # `log`
        name_tok = self.eat("IDENT", "expected log name after 'log'")
        val: Optional[A.Expr] = None
        if self.match("EQ"):
            val = self.parse_or()
            if self.at("IF") and self._has_else_after_if():
                self.eat("IF")
                cond_e = self.parse_or()
                self.eat("ELSE", "expected 'else' in conditional expression")
                else_e = self.parse_or()
                val = A.IfExpr(
                    A.Span(val.span.line, val.span.col, else_e.span.end_line, else_e.span.end_col),
                    val, cond_e, else_e,
                )
        cond: Optional[A.Expr] = None
        if self.match("IF"):
            cond = self.parse_expr()
        return A.LogStmt(self.span_from(start), name_tok.value, val, cond)

    def parse_func_def(self) -> A.FuncDef:
        start = self.eat("IDENT")
        self.eat("LPAREN")
        params: List[A.Param] = []
        if not self.at("RPAREN"):
            params.append(self.parse_param())
            while self.match("COMMA"):
                if self.at("RPAREN"):
                    break
                params.append(self.parse_param())
        self.eat("RPAREN")

        ret_type: Optional[A.TypeExpr] = None
        if self.match("ARROW"):
            ret_type = self.parse_return_type()

        body: List[A.Stmt] = []
        eq_tok = self.match("EQ")
        if eq_tok is not None and not self.at("NEWLINE"):
            expr = self.parse_expr_list()
            body.append(A.ExprStmt(expr.span, expr))
        else:
            if eq_tok is not None:
                self.error(eq_tok, "multi-line function headers do not take '='")
            body = self._parse_block("expected indented function body")
        if body:
            end_sp = body[-1].span
            span = A.Span(start.line, start.col, end_sp.end_line, end_sp.end_col)
        else:
            span = self.span_from(start)
        return A.FuncDef(span, start.value, params, ret_type, body)

    def _parse_block(self, indent_err: str) -> List[A.Stmt]:
        if not self.match("NEWLINE"):
            self.error(self.cur(), indent_err)
            raise _SyntaxAbort()
        self.skip_newlines()
        self.eat("INDENT", indent_err)
        body: List[A.Stmt] = []
        while not self.at("DEDENT", "EOF"):
            try:
                stmt = self.parse_stmt()
                if stmt is not None:
                    body.append(stmt)
                if not self.at("DEDENT", "EOF"):
                    prev = self.tokens[max(self.pos - 1, 0)]
                    if prev.kind != "DEDENT":
                        self.eat("NEWLINE")
            except _SyntaxAbort:
                self.sync_line()
            self.skip_newlines()
        self.match("DEDENT")
        return body

    def parse_param(self) -> A.Param:
        start = self.eat("IDENT", "expected parameter name")
        if self.at("LPAREN"):
            self.eat("LPAREN")
            fn_params: List[A.Param] = []
            while not self.at("RPAREN", "EOF"):
                fn_params.append(self.parse_param())
                self.match("COMMA")
            self.eat("RPAREN")
            return A.Param(self.span_from(start), start.value, is_fn_param=True, fn_params=fn_params)
        if self.at("LBRACK"):
            shape = self.parse_bracket_axis_spec()
            return A.Param(self.span_from(start), start.value, shape=shape)
        if self.match("COLON"):
            ty = self.parse_type_expr()
            return A.Param(self.span_from(start), start.value, shape=ty.shape, type_expr=ty)
        return A.Param(self.span_from(start), start.value)

    def parse_return_type(self) -> A.TypeExpr:
        start = self.cur()
        if self.at("LBRACK"):
            shape = self.parse_bracket_axis_spec()
            # Optional element type immediately after `]` (if not `=` / `NEWLINE`)
            if self.at("IDENT", "LPAREN", "AMP"):
                elem = self.parse_elem_type()
                return A.TypeExpr(self.span_from(start), shape, elem)
            return A.TypeExpr(self.span_from(start), shape, "float")
        return self.parse_type_expr()

    # ---- types & axis specs ----

    def parse_type_expr(self) -> A.TypeExpr:
        start = self.cur()
        shape: Optional[A.AxisSpec] = None
        if self.at("LBRACK"):
            shape = self.parse_bracket_axis_spec()
        elem = self.parse_elem_type()
        return A.TypeExpr(self.span_from(start), shape, elem)

    def parse_elem_type(self):
        if self.match("AMP"):
            return "&" + self.eat("IDENT", "expected index name after '&'").value
        if self.match("LPAREN"):
            elems = [self.parse_type_expr()]
            while self.match("COMMA"):
                elems.append(self.parse_type_expr())
            self.eat("RPAREN")
            return elems
        tok = self.eat("IDENT", "expected element type name")
        return tok.value

    def parse_bracket_axis_spec(self) -> A.AxisSpec:
        start = self.eat("LBRACK")
        groups: List[List[A.AxisItem]] = []
        current: List[A.AxisItem] = []
        while not self.at("RBRACK", "EOF"):
            if self.match("SEMI"):
                groups.append(current)
                current = []
                continue
            current.append(self.parse_axis_item())
        groups.append(current)
        self.eat("RBRACK")
        return A.AxisSpec(self.span_from(start), groups)

    def parse_axis_item(self) -> A.AxisItem:
        tok = self.cur()
        if tok.kind == "ELLIPSIS":
            self.pos += 1
            return A.AxisItem(self.span_from(tok, tok), "ellipsis", name="...")
        if tok.kind == "NUMBER":
            self.pos += 1
            return A.AxisItem(self.span_from(tok, tok), "number", name=tok.value)
        if tok.kind == "LPAREN":
            self.pos += 1
            items: List[A.AxisItem] = []
            while not self.at("RPAREN", "EOF"):
                items.append(self.parse_axis_item())
            self.eat("RPAREN")
            return A.AxisItem(self.span_from(tok), "tuple", items=items)
        name_tok = self.eat("IDENT", "expected axis name")
        dom: Optional[A.Expr] = None
        if self.match("COLON"):
            dom = self.parse_postfix()
        return A.AxisItem(self.span_from(name_tok), "ident", name=name_tok.value, domain=dom)

    # ---- expressions (precedence climbing) ----

    def parse_expr_list(self, grouped=False) -> A.Expr:
        # Commas form tuples at statement boundaries and inside grouping
        # parentheses. Calls, indices and loop bindings own their separators.
        start = self.cur()
        if grouped:
            self.eat("LPAREN")
        first = self.parse_expr()
        if not self.at("COMMA"):
            if grouped:
                self.eat("RPAREN")
            return first
        items = [first]
        while self.match("COMMA"):
            if grouped and self.at("RPAREN"):
                break
            items.append(self.parse_expr())
        if grouped:
            self.eat("RPAREN")
        return A.TupleExpr(self.span_from(start), items)

    def parse_expr(self) -> A.Expr:
        # Leave ordered folds ("for ... with") to the standard parser.
        if self.at("FOR"):
            end = 1
            names, packs = [], []
            while True:
                if self.peek(end).kind == "IDENT":
                    names.append(self.peek(end).value)
                    end += 1
                elif (self.peek(end).kind == "LPAREN" and self.peek(end + 1).kind == "IDENT"
                      and self.peek(end + 2).kind == "RPAREN"):
                    names.append(self.peek(end + 1).value)
                    packs.append(names[-1])
                    end += 3
                else:
                    break
            if names and self.peek(end).kind == "DOT":
                start, first = self.cur(), self.peek(1)
                self.pos += end + 1
                words = tuple(names)
                if not packs and len(words) == 3 and words[1] == "in":
                    names, axes = words[:1], words[2:]
                    self.axis_reads[first.line, first.col] = (axes[0], True)
                else:
                    names = axes = words
                body = self._comprehension_block() if self.at("NEWLINE") else self.parse_expr()
                span = A.Span(start.line, start.col, body.span.end_line, body.span.end_col)
                return A.Comprehension(span, axes, names, body, tuple(packs))
        if self.at("FOR", "SCAN"):
            return self.parse_loop_expr()
        return self.parse_conditional()

    def _comprehension_block(self) -> A.Expr:
        stmts = self._parse_block("expected indented comprehension body")
        if not stmts or not isinstance(stmts[-1], A.ExprStmt):
            self.error(stmts[-1].span if stmts else self.cur(), "comprehension must end with an expression")
            raise _SyntaxAbort()
        result = stmts[-1].expr
        bindings = []
        for stmt in stmts[:-1]:
            if (not isinstance(stmt, A.AssignStmt) or not isinstance(stmt.target, A.Name)
                    or isinstance(stmt.value, A.Typed)):
                self.error(stmt.span, "expected 'name = expression' before the comprehension result")
                continue
            bindings.append(A.Binding(stmt.target.span, stmt.target.id, stmt.value))
        if not bindings:
            return result
        start = bindings[0].span
        span = A.Span(start.line, start.col, result.span.end_line, result.span.end_col)
        return A.Block(span, bindings, result)

    def parse_loop_expr(self) -> A.LoopExpr:
        start = self.cur()
        kind = start.value  # "for" or "scan"
        self.pos += 1
        ax_tok = self.eat("IDENT", f"expected loop variable after '{kind}'")
        pack: Optional[A.DimArg] = None
        bound: Optional[A.Expr] = None
        reverse = kind == "for" and self.cur().value == "in" and self.peek().value == "reverse"
        exclusive = kind == "scan" and self.cur().value == "exclusive"
        if exclusive:
            mode = "index"
            self.contextual_keywords.add(self.cur())
            self.pos += 1
        elif reverse:
            mode = "index"
            self.contextual_keywords.update((self.cur(), self.peek()))
            self.pos += 2
        elif of_tok := self.match("OF"):
            if kind == "scan":
                self.error(of_tok, "'scan' iterates over an index ('scan l with ...'), not an axis tuple")
            mode = "of"
            pack = self.parse_dim_arg()
        else:
            mode = "index"
            if self.match("TO"):
                bound = self.parse_conditional()
        self.eat("WITH", f"expected 'with' in '{kind}' header")
        binds: List[A.Binding] = []
        while True:
            acc_tok = self.eat("IDENT", "expected state variable after 'with'")
            self.eat("EQ", "expected '=' after state variable in 'with'")
            init_expr = self.parse_conditional()
            binds.append(
                A.Binding(
                    A.Span(acc_tok.line, acc_tok.col, init_expr.span.end_line, init_expr.span.end_col),
                    acc_tok.value,
                    init_expr,
                )
            )
            if not self.match("COMMA"):
                break
        body = self._parse_block(f"expected indented body for '{kind}'")
        if body:
            end_sp = body[-1].span
            span = A.Span(start.line, start.col, end_sp.end_line, end_sp.end_col)
        else:
            span = self.span_from(start)
        return A.LoopExpr(span, kind, mode, ax_tok.value, pack, bound, binds, body, reverse, exclusive)

    def parse_conditional(self) -> A.Expr:
        expr = self.parse_or()
        if self.match("IF"):
            cond = self.parse_or()
            self.eat("ELSE", "expected 'else' in conditional expression")
            else_expr = self.parse_conditional()
            return A.IfExpr(A.Span(expr.span.line, expr.span.col, else_expr.span.end_line, else_expr.span.end_col),
                            expr, cond, else_expr)
        return expr

    def parse_or(self) -> A.Expr:
        left = self.parse_and()
        while self.match("OR"):
            right = self.parse_and()
            left = A.Binary(A.Span(left.span.line, left.span.col, right.span.end_line, right.span.end_col),
                            "or", left, right)
        return left

    def parse_and(self) -> A.Expr:
        left = self.parse_compare()
        while self.match("AND"):
            right = self.parse_compare()
            left = A.Binary(A.Span(left.span.line, left.span.col, right.span.end_line, right.span.end_col),
                            "and", left, right)
        return left

    def parse_compare(self) -> A.Expr:
        left = self.parse_add()
        if not self.at("EQEQ", "NE", "LT", "LE", "GT", "GE"):
            return left
        parts: List[A.Expr] = []
        cur = left
        while self.at("EQEQ", "NE", "LT", "LE", "GT", "GE"):
            op_tok = self.cur()
            self.pos += 1
            right = self.parse_add()
            parts.append(A.Binary(A.Span(cur.span.line, cur.span.col, right.span.end_line, right.span.end_col),
                                  op_tok.value, cur, right))
            cur = right
        res = parts[0]
        for p in parts[1:]:
            res = A.Binary(A.Span(res.span.line, res.span.col, p.span.end_line, p.span.end_col),
                           "and", res, p)
        return res

    def parse_add(self) -> A.Expr:
        left = self.parse_mul()
        while self.at("PLUS", "MINUS"):
            op_tok = self.cur()
            self.pos += 1
            right = self.parse_mul()
            left = A.Binary(A.Span(left.span.line, left.span.col, right.span.end_line, right.span.end_col),
                            op_tok.value, left, right)
        return left

    def parse_mul(self) -> A.Expr:
        left = self.parse_unary()
        while self.at("STAR", "SLASH", "FLOORDIV", "PERCENT", "CONTRACT"):
            op_tok = self.cur()
            self.pos += 1
            right = self.parse_unary()
            span = A.Span(left.span.line, left.span.col, right.span.end_line, right.span.end_col)
            if op_tok.kind == "CONTRACT":
                axes = [a for a in op_tok.value.split() if a]
                left = A.Contract(span, axes, left, right)
            else:
                left = A.Binary(span, op_tok.value, left, right)
        return left

    def parse_unary(self) -> A.Expr:
        if self.at("MINUS", "PLUS", "NOT"):
            op_tok = self.cur()
            self.pos += 1
            operand = self.parse_unary()
            return A.Unary(A.Span(op_tok.line, op_tok.col, operand.span.end_line, operand.span.end_col),
                           op_tok.value, operand)
        # Prefix reduction: `sum{i} expr`, `mean{(b tok)} expr`, `Σ_i expr`
        if self._looks_like_prefix_reduce():
            return self.parse_reduce()
        return self.parse_power()

    def _looks_like_prefix_reduce(self) -> bool:
        tok = self.cur()
        if tok.kind != "IDENT" or tok.value not in REDUCTION_OPS:
            return False
        nxt = self.peek(1)
        if nxt.kind == "UNDERSCORE":
            return True
        if nxt.kind == "LBRACE" and not nxt.space_before:
            # Find matching `}`
            depth = 0
            k = 1
            while True:
                t = self.peek(k)
                if t.kind == "EOF":
                    return False
                if t.kind == "LBRACE":
                    depth += 1
                elif t.kind == "RBRACE":
                    depth -= 1
                    if depth == 0:
                        after = self.peek(k + 1)
                        if after.kind == "LPAREN" and not after.space_before:
                            self.error(after, REDUCTION_SPACE)
                        return after.kind not in ("NEWLINE", "EOF", "RPAREN", "RBRACK", "RBRACE", "COMMA")
                k += 1
        return False

    def parse_reduce(self) -> A.ReduceExpr:
        start = self.eat("IDENT")
        dims: List[A.DimArg] = []
        if self.match("UNDERSCORE"):
            if self.at("LBRACE"):
                self.eat("LBRACE")
                while not self.at("RBRACE", "EOF"):
                    if self.match("SEMI"):
                        continue
                    dims.append(self.parse_dim_arg())
                self.eat("RBRACE")
            else:
                dims.append(self.parse_dim_arg())
        else:
            self.eat("LBRACE")
            while not self.at("RBRACE", "EOF"):
                if self.match("SEMI"):
                    continue
                dims.append(self.parse_dim_arg())
            self.eat("RBRACE")
        body = self.parse_mul()
        return A.ReduceExpr(self.span_from(start), start.value, dims, body)

    def parse_power(self) -> A.Expr:
        base = self.parse_postfix()
        if self.match("CARET"):
            exp = self.parse_unary()
            return A.Binary(A.Span(base.span.line, base.span.col, exp.span.end_line, exp.span.end_col),
                            "^", base, exp)
        return base

    def parse_postfix(self) -> A.Expr:
        expr = self.parse_primary()
        while True:
            # Function call `callee(...)` or struct constructor `TypeName(f=v, ...)`
            if self.at("LPAREN") and not self.cur().space_before:
                self.eat("LPAREN")
                if (
                    isinstance(expr, A.Name)
                    and not self.at("RPAREN")
                    and self.at("IDENT")
                    and self.peek(1).kind == "EQ"
                ):
                    fields: List[Tuple[str, A.Expr]] = []
                    while not self.at("RPAREN", "EOF"):
                        label = self.eat("IDENT", "expected field name in struct constructor")
                        self.field_labels[label.line, label.col] = expr.id
                        fname = label.value
                        self.eat("EQ", "expected '=' after field name")
                        fval = self.parse_expr()
                        fields.append((fname, fval))
                        if not self.match("COMMA"):
                            break
                    end_tok = self.eat("RPAREN")
                    expr = A.StructLit(
                        A.Span(expr.span.line, expr.span.col, end_tok.line, end_tok.end_col),
                        expr.id,
                        fields,
                    )
                    continue

                args: List[A.Expr] = []
                if not self.at("RPAREN"):
                    args.append(self.parse_expr())
                    while self.match("COMMA"):
                        if self.at("RPAREN"):
                            break
                        args.append(self.parse_expr())
                end_tok = self.eat("RPAREN")
                expr = A.CallExpr(A.Span(expr.span.line, expr.span.col, end_tok.line, end_tok.end_col),
                                  expr, args)
                continue

            # Tensor indexing: `x[...]`
            if self.at("LBRACK") and not self.cur().space_before:
                items, end_tok = self.parse_index_brackets()
                expr = A.IndexExpr(A.Span(expr.span.line, expr.span.col, end_tok.line, end_tok.end_col),
                                   expr, items)
                continue

            # Postfix `{...}`: either function DimBind or tensor AxisOp
            if self.at("LBRACE") and not self.cur().space_before:
                if self._brace_is_axis_op():
                    ops, constraint, end_tok = self.parse_axis_ops()
                    expr = A.AxisOp(A.Span(expr.span.line, expr.span.col, end_tok.line, end_tok.end_col),
                                    expr, ops, constraint)
                else:
                    in_dims, named_dims, out_dims, end_tok = self.parse_dim_bind()
                    expr = A.DimBind(A.Span(expr.span.line, expr.span.col, end_tok.line, end_tok.end_col),
                                     expr, in_dims, out_dims, named_dims=named_dims)
                continue

            # Member / field projection: `expr.attr`
            if self.at("DOT") and not self.cur().space_before:
                self.eat("DOT")
                attr = self.eat("IDENT", "expected field or member name after '.'")
                expr = A.MemberExpr(A.Span(expr.span.line, expr.span.col, attr.line, attr.end_col),
                                    expr, attr.value)
                continue

            break
        return expr

    def _brace_is_axis_op(self) -> bool:
        """True if `{...}` is a tensor axis op (rename/ravel/unravel/group), not a function DimBind.

        Rules:
        - Contains `->` at depth 1 -> DimBind (`concat{p=e q=d -> r}`, `upconv{-> p}`).
        - Contains `=` at depth 1 AND immediately followed by `(` -> DimBind (`dconv{p=o}(x, k)`).
        - Contains `=` at depth 1 (not followed by `(` and no `->`) -> AxisOp (`x{new=old}`, `x{tok=ravel(gz gy gx)}`).
        - No `=` at depth 1 -> DimBind (`softmax{t}(x)`).
        """
        depth = 0
        has_eq = False
        has_arrow = False
        k = 0
        while True:
            t = self.peek(k)
            if t.kind == "EOF":
                return False
            if t.kind in ("LBRACE", "LPAREN", "LBRACK"):
                depth += 1
            elif t.kind in ("RBRACE", "RPAREN", "RBRACK"):
                depth -= 1
                if depth == 0:
                    if has_arrow or not has_eq:
                        return False
                    nxt = self.peek(k + 1)
                    if nxt.kind == "LPAREN" and not nxt.space_before:
                        return False
                    return True
            elif depth == 1 and t.kind == "EQ":
                has_eq = True
            elif depth == 1 and t.kind == "ARROW":
                has_arrow = True
            k += 1

    def parse_axis_ops(self) -> Tuple[List[A.AxisOpItem], Optional[A.Expr], Token]:
        self.eat("LBRACE")
        ops: List[A.AxisOpItem] = []
        constraint: Optional[A.Expr] = None
        while not self.at("RBRACE", "COLON", "EOF"):
            t_start = self.cur()
            target = self.parse_dim_arg()
            self.eat("EQ", "expected '=' in axis rename/ravel/unravel")
            mode = "rename"
            if self.at("IDENT") and self.cur().value == "ravel" and self.peek(1).kind == "LPAREN":
                self.eat("IDENT")
                source = self.parse_dim_arg()
                mode = "ravel"
            elif self.at("IDENT") and self.cur().value == "unravel" and self.peek(1).kind == "LPAREN":
                self.eat("IDENT")
                source = self.parse_dim_arg()
                mode = "unravel"
            else:
                source = self.parse_dim_arg()
                if target.kind == "tuple" and source.kind == "ident":
                    mode = "unravel"
                elif target.kind == "ident" and source.kind == "tuple":
                    mode = "group"
            ops.append(A.AxisOpItem(self.span_from(t_start), target, source, mode=mode))
        if self.match("COLON"):
            constraint = self.parse_expr()
        end_tok = self.eat("RBRACE")
        return ops, constraint, end_tok

    def parse_dim_bind(self) -> Tuple[List[A.DimArg], List[Tuple[str, A.DimArg]], Optional[List[A.DimArg]], Token]:
        self.eat("LBRACE")
        in_dims: List[A.DimArg] = []
        named_dims: List[Tuple[str, A.DimArg]] = []
        out_dims: Optional[List[A.DimArg]] = None
        while not self.at("RBRACE", "ARROW", "EOF"):
            if self.at("IDENT") and self.peek(1).kind == "EQ":
                slot = self.eat("IDENT").value
                self.eat("EQ")
                arg = self.parse_dim_arg()
                named_dims.append((slot, arg))
            else:
                in_dims.append(self.parse_dim_arg())
        if self.match("ARROW"):
            out_dims = []
            while not self.at("RBRACE", "EOF"):
                out_dims.append(self.parse_dim_arg())
        end_tok = self.eat("RBRACE")
        return in_dims, named_dims, out_dims, end_tok

    def parse_dim_arg(self) -> A.DimArg:
        tok = self.cur()
        if tok.kind == "LPAREN":
            self.pos += 1
            items: List[A.DimArg] = []
            while not self.at("RPAREN", "EOF"):
                items.append(self.parse_dim_arg())
            self.eat("RPAREN")
            return A.DimArg(self.span_from(tok), "tuple", items=items)
        if tok.kind == "STAR":
            self.pos += 1
            return A.DimArg(self.span_from(tok, tok), "star", name="*")
        ident = self.eat("IDENT", "expected axis name")
        if self.match("OF"):
            pack = self.parse_dim_arg()
            return A.DimArg(self.span_from(tok), "pack_of", name=ident.value, items=[pack])
        return A.DimArg(self.span_from(ident, ident), "ident", name=ident.value)

    def parse_index_brackets(self) -> Tuple[List[A.IndexItem], Token]:
        self.eat("LBRACK")
        items: List[A.IndexItem] = []
        while not self.at("RBRACK", "EOF"):
            items.append(self.parse_index_item())
            self.match("COMMA")
        end_tok = self.eat("RBRACK")
        return items, end_tok

    def _looks_like_index_bind(self) -> bool:
        """Check for `ident = expr` or `(a b) = expr` inside `[...]`."""
        if self.at("IDENT") and self.peek(1).kind == "EQ":
            return True
        if self.at("LPAREN"):
            depth = 0
            k = 0
            while True:
                t = self.peek(k)
                if t.kind == "EOF":
                    return False
                if t.kind == "LPAREN":
                    depth += 1
                elif t.kind == "RPAREN":
                    depth -= 1
                    if depth == 0:
                        return self.peek(k + 1).kind == "EQ"
                elif t.kind not in ("IDENT",):
                    return False
                k += 1
        return False

    def parse_index_item(self) -> A.IndexItem:
        start = self.cur()
        if self._looks_like_index_bind():
            target = self.parse_dim_arg()
            self.eat("EQ")
            expr = self.parse_expr()
            return A.IndexItem(self.span_from(start), target, expr)
        expr = self.parse_expr()
        return A.IndexItem(expr.span, None, expr)

    def parse_primary(self) -> A.Expr:
        tok = self.cur()
        if tok.kind == "NUMBER":
            self.pos += 1
            return A.Num(self.span_from(tok, tok), tok.value)
        if tok.kind == "IDENT":
            self.pos += 1
            return A.Name(self.span_from(tok, tok), tok.value)
        if tok.kind == "BAR":
            self.pos += 1
            name = self.eat("IDENT", "expected a coordinate name, use abs(x) for absolute value")
            inner = A.Name(self.span_from(name, name), name.value)
            end_tok = self.eat("BAR", "expected closing '|' after coordinate name, use abs(x) for absolute value")
            return A.SizeExpr(A.Span(tok.line, tok.col, end_tok.line, end_tok.end_col), inner)
        if tok.kind == "LPAREN":
            return self.parse_expr_list(grouped=True)

        self.error(tok, f"unexpected token {tok.kind} ({tok.value!r}) in expression")
        raise _SyntaxAbort()


def parse(source: str, path: str = "<stdin>") -> Tuple[A.Program, List[ParseError]]:
    tokens, lex_errors = tokenize(source)
    parser = Parser(tokens, path, source.splitlines())
    prog = parser.parse_program()
    errs = [ParseError(e.line, e.col, e.message) for e in lex_errors] + parser.errors
    from .bindings import resolve
    resolve(prog, errs)
    return prog, errs
