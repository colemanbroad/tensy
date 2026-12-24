// Tree-sitter grammar for Tensy — structured, indentation-aware AST for
// fine-grained Helix selection expansion/shrinking, highlights, and textobjects.

const PREC = {
  IF: 1,
  OR: 2,
  AND: 3,
  COMPARE: 4,
  ADD: 5,
  MUL: 6,
  REDUCE: 7,
  UNARY: 8,
  POWER: 9,
  POSTFIX: 10,
};

module.exports = grammar({
  name: 'tensy',
  word: $ => $.identifier,

  externals: $ => [
    $._newline,
    $._indent,
    $._dedent,
    $._skip_nl,
  ],

  extras: $ => [
    /[ \t\f]/,
    $.comment,
    $._skip_nl,
  ],

  conflicts: $ => [
    [$.type_expression, $._expression],
    [$._dim_arg, $._expression],
    [$.function_definition, $._expression],
  ],

  rules: {
    source_file: $ => repeat($._top_statement),

    _top_statement: $ => choice(
      $.type_definition,
      $.function_definition,
      $.loop_assignment,
      $._block_expression,
      $._simple_statement,
    ),

    _statement: $ => choice(
      $.loop_assignment,
      $._block_expression,
      $._simple_statement,
    ),

    _simple_statement: $ => seq(
      choice(
        $.type_declaration,
        $.alias_definition,
        $.assert_statement,
        $.log_statement,
        $.assignment,
        $.expression_statement,
      ),
      choice($._newline, ';'),
    ),

    block: $ => seq(
      $._indent,
      repeat1($._statement),
      $._dedent,
    ),

    // ---- Top-level definitions ----

    // `type GptBlockW\n    ga sa : [m]float\n    ...`
    type_definition: $ => seq(
      'type',
      field('name', $.identifier),
      choice(
        seq($._newline, field('body', $.type_body)),
        seq(field('base', $.identifier), choice($._newline, ';')),
      ),
    ),

    type_body: $ => seq(
      $._indent,
      repeat1(seq($.type_declaration, $._newline)),
      $._dedent,
    ),

    // `f(x[i ...], p : Foo) -> [o]float\n    body`  or  `relu(x[...]) = x if x > 0 else 0`
    function_definition: $ => seq(
      field('name', $.identifier),
      field('parameters', $.parameter_list),
      optional(seq(
        choice('->', '→'),
        field('return_type', $.type_expression),
      )),
      choice(
        seq('=', field('body', $._statement_value), $._newline),
        seq('=', field('body', alias($.block_comprehension, $.comprehension))),
        seq($._newline, field('body', $.block)),
      ),
    ),

    parameter_list: $ => seq(
      token.immediate('('),
      optional(seq(
        $.parameter,
        repeat(seq(',', $.parameter)),
        optional(','),
      )),
      ')',
    ),

    parameter: $ => choice(
      // Compile-time function parameter: `f(x[p], w)`
      seq(
        field('name', $.identifier),
        field('fn_parameters', $.parameter_list),
      ),
      // Typed parameter: `p : [...]GptBlockW` or `k : int`
      seq(
        field('name', $.identifier),
        ':',
        field('type', $.type_expression),
      ),
      // Pattern parameter: `x[pos dim ...]`
      seq(
        field('name', $.identifier),
        field('shape', $.axis_spec),
      ),
      // Untyped bare parameter: `eps`
      field('name', $.identifier),
    ),

    // ---- Simple statements ----

    _decl_names: $ => repeat1($.identifier),

    // `ga sa : [m]float`
    type_declaration: $ => seq(
      field('name', $._decl_names),
      ':',
      field('type', $.type_expression),
      optional(seq('=', field('value', choice($.vector_literal, $._expression)))),
    ),

    vector_literal: $ => seq('[', repeat(seq(optional('-'), $.number, optional(','))), ']'),

    // `vox := (gz gy gx)`
    alias_definition: $ => seq(
      field('name', $.identifier),
      ':=',
      field('value', choice($.type_expression, $._expression)),
    ),

    assert_statement: $ => seq(
      'assert',
      field('condition', $._expression),
    ),

    // `log ls = expr` or `log ls = expr if cond` or `log x`
    log_statement: $ => prec(2, seq(
      alias('log', $.log_keyword),
      field('name', $.identifier),
      optional(seq(
        '=',
        field('value', $._expression),
        optional(seq('if', field('condition', $._expression))),
      )),
    )),

    assignment: $ => seq(
      field('left', $._statement_value),
      '=',
      field('right', $._statement_value),
    ),

    loop_assignment: $ => seq(
      field('left', $._statement_value),
      '=',
      field('right', $._block_expression),
    ),

    loop_bind: $ => seq(
      field('name', $.identifier),
      '=',
      field('init', $._expression),
    ),

    loop_with: $ => seq(
      'with',
      $.loop_bind,
      repeat(seq(',', $.loop_bind)),
    ),

    loop_expression: $ => seq(
      choice(
        seq('for', field('axis', $.identifier), optional(choice(
          seq('in', 'reverse'),
          seq('of', field('pack', $._dim_arg)),
          seq('to', field('bound', $._expression)),
        ))),
        seq('scan', field('axis', $.identifier), optional(choice(
          'exclusive',
          seq('to', field('bound', $._expression)),
        ))),
      ),
      field('bindings', $.loop_with),
      $._newline,
      field('body', $.block),
    ),

    expression_statement: $ => $._statement_value,

    _statement_value: $ => choice(
      $._expression,
      alias($.bare_tuple, $.tuple_expression),
    ),

    bare_tuple: $ => seq($._expression, repeat1(seq(',', $._expression))),

    // ---- Types & Axis Specs ----

    type_expression: $ => choice(
      // `[b p k]float` or `[b gz gy gx](Gz, Gy, Gx)` or `[m]&a` or `[o ...]`
      seq(
        field('shape', $.axis_spec),
        optional(field('element', choice($.ix_type, $.identifier, $.tuple_type))),
      ),
      field('element', $.ix_type),
      field('element', $.tuple_type),
      field('element', $.identifier),
    ),

    ix_type: $ => seq('&', field('axis', $.identifier)),

    tuple_type: $ => seq(
      '(',
      $.type_expression,
      repeat1(seq(',', $.type_expression)),
      optional(','),
      ')',
    ),

    axis_spec: $ => seq(
      '[',
      repeat(choice(
        $.axis_item,
        ';',
      )),
      ']',
    ),

    axis_item: $ => choice(
      $.ellipsis,
      $.number,
      seq(field('name', $.identifier), optional(seq(':', field('domain', $.identifier)))),
      seq('(', repeat1($.axis_item), ')'),
    ),

    // ---- Expressions (precedence-stratified for fine-grained selection) ----

    _block_expression: $ => choice(
      $.loop_expression,
      alias($.block_comprehension, $.comprehension),
    ),

    _comprehension_axis: $ => choice(
      field('axis', $.identifier),
      seq('(', field('axis', $.identifier), ')'),
    ),

    _comprehension_header: $ => seq(
      'for', choice(
        seq(field('axis', $.identifier), 'in', field('source', $.identifier)),
        repeat1($._comprehension_axis),
      ),
      '.',
    ),

    block_comprehension: $ => seq(
      $._comprehension_header, $._newline, field('body', $.block),
    ),

    comprehension: $ => prec.right(seq(
      $._comprehension_header, field('body', $._expression),
    )),

    _expression: $ => choice(
      $.comprehension,
      $.if_expression,
      $.binary_expression,
      $.contraction_expression,
      $.reduce_expression,
      $.unary_expression,
      $.power_expression,
      $.call_expression,
      $.index_expression,
      $.member_expression,
      $.dim_bind,
      $.size_expression,
      $.parenthesized_expression,
      $.tuple_expression,
      $.identifier,
      $.number,
    ),

    if_expression: $ => prec.right(PREC.IF, seq(
      field('consequence', $._expression),
      'if',
      field('condition', $._expression),
      'else',
      field('alternative', $._expression),
    )),

    binary_expression: $ => choice(
      prec.left(PREC.OR, seq(field('left', $._expression), field('operator', choice('or', '∨')), field('right', $._expression))),
      prec.left(PREC.AND, seq(field('left', $._expression), field('operator', choice('and', '∧')), field('right', $._expression))),
      prec.left(PREC.COMPARE, seq(
        field('left', $._expression),
        field('operator', choice('==', '!=', '≠', '<', '<=', '≤', '>', '>=', '≥')),
        field('right', $._expression),
      )),
      prec.left(PREC.ADD, seq(field('left', $._expression), field('operator', choice('+', '-')), field('right', $._expression))),
      prec.left(PREC.MUL, seq(field('left', $._expression), field('operator', choice('*', '/', '//', '%')), field('right', $._expression))),
    ),

    // `q *c k`, `o *{h c} p.u`
    contraction_expression: $ => prec.left(PREC.MUL, seq(
      field('left', $._expression),
      field('operator', $.contraction),
      field('right', $._expression),
    )),

    // `sum{k} expr`, `mean{(b tok)} expr`, `min{p ∈ s} expr`, `sum{k ; *} g.k^2`, `Σ_i expr`
    reduce_expression: $ => prec.right(PREC.REDUCE, choice(
      seq(
        field('operator', $.reduction_sub),
        field('body', $._expression),
      ),
      seq(
        field('operator', $.dim_bind),
        field('body', $._expression),
      ),
    )),

    unary_expression: $ => prec.right(PREC.UNARY, seq(
      field('operator', choice('-', '+', 'not', '¬')),
      field('operand', $._expression),
    )),

    power_expression: $ => prec.right(PREC.POWER, seq(
      field('base', $._expression),
      '^',
      field('exponent', $._expression),
    )),

    // `gelu(x)`, `softmax{t}(x)`, `grad{p}(gptloss)(pp, tk, y)`, `Lsd3D(off=off, ...)`, `log(x)`
    call_expression: $ => prec.left(PREC.POSTFIX, seq(
      field('callee', choice($._expression, alias('log', $.identifier))),
      field('arguments', $.argument_list),
    )),

    argument_list: $ => seq(
      token.immediate('('),
      optional(seq(
        choice($.keyword_argument, $._expression),
        repeat(seq(',', choice($.keyword_argument, $._expression))),
        optional(','),
      )),
      ')',
    ),

    keyword_argument: $ => seq(
      field('name', $.identifier),
      '=',
      field('value', $._expression),
    ),

    // `x[p = p + k - r]`, `z[l = 3]`, `x[(gz gy gx) = ti]`
    index_expression: $ => prec.left(PREC.POSTFIX, seq(
      field('tensor', $._expression),
      field('indices', $.index_list),
    )),

    index_list: $ => seq(
      '[',
      optional(seq(
        $.index_item,
        repeat(seq(optional(','), $.index_item)),
        optional(','),
      )),
      ']',
    ),

    index_item: $ => choice(
      seq(field('target', $._dim_arg), '=', field('value', $._expression)),
      field('value', $._expression),
    ),

    // `p.n1.g`, `z.q`
    member_expression: $ => prec.left(PREC.POSTFIX, seq(
      field('object', $._expression),
      '.',
      field('name', $.identifier),
    )),

    // `softmax{t}`, `x{tok=ravel(gz gy gx)}`, `concat{tok reg → a}`, `ccstep1{p ∈ s}`
    dim_bind: $ => prec.left(PREC.POSTFIX, seq(
      field('target', $._expression),
      field('bindings', $.brace_group),
    )),

    brace_group: $ => seq(
      token.immediate('{'),
      repeat(choice(
        $.axis_binding,
        $.pack_binding,
        $._dim_arg,
        choice('->', '→'),
        ';',
        ',',
        '*',
        '|',
      )),
      '}',
    ),

    axis_binding: $ => seq(
      field('target', $._dim_arg),
      '=',
      field('source', choice(
        $.axis_fn_call,
        $._dim_arg,
      )),
    ),

    axis_fn_call: $ => seq(
      field('callee', $.identifier),
      token.immediate('('),
      repeat1($._dim_arg),
      ')',
    ),

    pack_binding: $ => seq(
      field('axis', $.identifier),
      'of',
      field('pack', $._dim_arg),
    ),

    _dim_arg: $ => choice(
      $.identifier,
      $.dim_tuple,
    ),

    dim_tuple: $ => seq('(', repeat1($._dim_arg), ')'),

    // `|p|`, `|Layer|`
    size_expression: $ => seq('|', field('expr', $.identifier), '|'),

    parenthesized_expression: $ => seq('(', $._expression, ')'),

    tuple_expression: $ => seq(
      '(',
      $._expression,
      repeat1(seq(',', $._expression)),
      optional(','),
      ')',
    ),

    // ---- Lexical tokens ----

    comment: $ => /#.*/,

    number: $ => /\d+(\.\d+)?([eE][+-]?\d+)?/,

    identifier: $ => /\p{L}[\p{L}\p{N}_]*['"]*/,

    ellipsis: $ => '...',

    // Contraction: `*d` or `*{h c}` (no space after `*`).
    contraction: $ => /\*(\p{L}[\p{L}\p{N}_]*['"]*|\{[^}]*\})/,

    // Underscore reduction form: `Σ_i`, `Π_i`
    reduction_sub: $ => token(prec(1, /(Σ|Π)_(\p{L}[\p{L}\p{N}_]*['"]*|\{[^}]*\})/)),
  },
});
