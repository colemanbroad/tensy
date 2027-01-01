// Tree-sitter grammar for Tensy. It follows go/syntax/parser.go.

const PREC = { LOOP: 0, IF: 1, OR: 2, AND: 3, NOT: 4, COMPARE: 5, ADD: 6, REDUCE: 7, MUL: 8, UNARY: 9, POWER: 10, POSTFIX: 11 };

const commaSep1 = rule => seq(rule, repeat(seq(',', rule)));
const arrow = choice('->', '→');

module.exports = grammar({
  name: 'tensy',
  word: $ => $.identifier,
  externals: $ => [$._newline, $._indent, $._dedent, $._skip_nl],
  extras: $ => [/[ \t\f]/, $.comment, $._skip_nl],
  // f{i}(x) or x{i → j}, and muon.adam(g) or w.b
  conflicts: $ => [[$.target, $._expression], [$.call, $._expression], [$.qualified, $._expression]],

  rules: {
    source_file: $ => repeat(choice($.type_definition, $.index_definition, $.function_definition, $.assignment)),

    // ---- definitions ----

    type_definition: $ => seq('type', field('name', $.identifier), $._newline, field('body', $.type_body)),

    type_body: $ => seq($._indent, repeat1(seq($.field_declaration, $._newline)), $._dedent),

    // ga sa : [m]float
    field_declaration: $ => seq(repeat1(field('name', $.identifier)), ':', field('type', $.type)),

    // The meaning of the letters in a file.
    index_definition: $ => seq('index', $._newline, field('body', $.index_body)),

    index_body: $ => seq($._indent, repeat1(seq($.index_declaration, $._newline)), $._dedent),

    // c c0 : Channel
    index_declaration: $ => seq(repeat1($._index), optional(seq(':', field('tag', $.identifier)))),

    // f(x[i ...], w : Layer) → [o ...] = x *i w.k
    // Several results have a type each, as in → [o], float
    function_definition: $ => seq(
      field('name', $.identifier),
      field('parameters', $.parameter_list),
      optional(seq(arrow, commaSep1(field('return_type', $.type)))),
      choice(seq('=', $._value_line), seq($._newline, field('body', $.block))),
    ),

    parameter_list: $ => seq(token.immediate('('), optional(commaSep1($.parameter)), optional(','), ')'),

    parameter: $ => seq(
      field('name', $.identifier),
      optional(choice(field('type', alias($.shaped, $.type)), seq(':', field('type', $.type)))),
    ),

    // y[i j]int, for which y : [i j]int is another way to write it
    shaped: $ => seq($.shape, optional($._element)),

    // [b j<3 (h w) ...]&vo, or &x.vo where several arrays have a vo
    type: $ => choice(seq($.shape, optional($._element)), $._element),
    _element: $ => choice(field('element', choice($.identifier, $.qualified)), $.position_type),
    position_type: $ => seq('&', optional(seq(field('array', $.identifier), '.')), field('index', $.identifier)),
    shape: $ => seq('[', repeat(choice($._index, alias($.sized, $.bound), $.group, $.ellipsis)), ']'),

    // j<3 in a type or a split. Other indices can follow, so the length is a number or a name such as n or x.p.
    sized: $ => seq($._index, '<', field('length', $._size)),
    _size: $ => choice($.number, $.identifier, alias($.path, $.member)),
    path: $ => seq(field('value', choice($.identifier, alias($.path, $.member))), '.', field('name', $.identifier)),

    // ---- statements ----

    block: $ => seq($._indent, repeat1($._statement), $._dedent),

    _statement: $ => choice($.assert_statement, $.assignment, $._value_line),

    assert_statement: $ => seq('assert', field('condition', $._expression), $._newline),

    // a, b = … and [d: a, b] = …
    assignment: $ => seq(field('left', choice(commaSep1($.target), $.unpacking)), '=', $._value_line),

    target: $ => field('name', $.identifier),
    unpacking: $ => seq('[', repeat1($._index), ':', $._names, ']'),
    unpacking_row: $ => seq('[', $._names, ']'),
    _names: $ => seq(commaSep1(choice($.target, $.unpacking_row)), optional(',')),

    // A loop with an indented body has already ended its line.
    _value_line: $ => choice(
      seq(field('value', choice($._expression, alias($.bare_tuple, $.tuple))), $._newline),
      field('value', $._block_expression),
    ),

    bare_tuple: $ => prec(-1, seq($._expression, repeat1(seq(',', $._expression)))),

    // ---- loops ----

    _block_expression: $ => choice(alias($.fold_block, $.fold), alias($.for_block, $.for_expression), alias($.block_sum, $.binary_expression), alias($.block_reduction, $.reduction)),

    // y + for i: and a body on the next lines
    block_sum: $ => choice(...[[PREC.ADD, choice('+', '-')], [PREC.MUL, choice('*', '/')]].map(([p, op]) =>
      prec.left(p, seq(field('left', $._expression), field('operator', op), field('right', $._block_expression))))),

    for_expression: $ => prec.right(PREC.LOOP, seq($._for, field('body', $._expression))),
    for_block: $ => seq($._for, $._newline, field('body', $.block)),

    // for p q, r < 2:
    _for: $ => seq('for', commaSep1(choice(repeat1($._index), $.bound)), ':'),
    bound: $ => prec.left(PREC.COMPARE, seq($._index, '<', field('length', $._expression))),

    // scan l < 3 with x = a, y = b:
    fold: $ => prec.right(PREC.LOOP, seq($._fold, field('body', $._expression))),
    fold_block: $ => seq($._fold, $._newline, field('body', $.block)),
    _fold: $ => seq(choice('fold', 'scan'), choice($._index, $.bound), 'with', commaSep1($.loop_variable), ':'),

    loop_variable: $ => seq(field('name', $.identifier), '=', field('start', $._expression)),

    // ---- expressions ----

    _expression: $ => choice(
      $.for_expression, $.fold, $.if_expression, $.binary_expression, $.contraction, $.reduction, $.unary_expression, $.power,
      $.call, $.gradient, $.selection, $.rename, $.member, $.parenthesized, $.tuple, $.array, $.identifier, $.number,
    ),

    if_expression: $ => prec.right(PREC.IF, seq(
      field('then', $._expression), 'if', field('condition', $._expression), 'else', field('else', $._expression),
    )),

    binary_expression: $ => choice(...[
      [PREC.OR, 'or'],
      [PREC.AND, 'and'],
      [PREC.COMPARE, choice('==', '!=', '≠', '<', '<=', '≤', '>', '>=', '≥')],
      [PREC.ADD, choice('+', '-')],
      [PREC.MUL, choice('*', '/', '//', '%')],
    ].map(([p, op]) => prec.left(p, seq(field('left', $._expression), field('operator', op), field('right', $._expression))))),

    // q *c k and q *{h c} k
    contraction: $ => prec.left(PREC.MUL, seq(field('left', $._expression), $.contract_operator, field('right', $._expression))),

    // No space may follow the star. `*d` is one token because the lexer cannot look past the star.
    contract_operator: $ => choice(
      token(prec(1, /\*\p{L}[\p{L}\p{N}_]*['"]*/)),
      seq(token(prec(1, '*{')), repeat1($._index), '}'),
    ),

    // sum{i j} x applies to the whole product that follows.
    reduction: $ => prec.right(PREC.REDUCE, seq($._reducer, field('body', $._expression))),
    block_reduction: $ => prec.right(PREC.REDUCE, seq($._reducer, field('body', $._block_expression))),
    _reducer: $ => seq(
      field('operator', choice('sum', 'prod', 'mean', 'max', 'min', 'any', 'all', 'argmax', 'argmin', 'argsort')),
      token.immediate('{'), repeat1($._index), '}',
    ),

    unary_expression: $ => choice(
      prec.right(PREC.NOT, seq('not', $._expression)),
      prec.right(PREC.UNARY, seq('-', $._expression)),
    ),

    power: $ => prec.right(PREC.POWER, seq(field('base', $._expression), '^', field('exponent', $._expression))),

    // dense{i → o}(x, w)
    call: $ => seq(
      field('function', choice($.identifier, $.qualified)),
      optional(field('indices', $.index_list)),
      field('arguments', $.arguments),
    ),

    index_list: $ => seq(token.immediate('{'), repeat(choice($._name_or_group, $.slice)), optional(seq(arrow, repeat($._name_or_group))), '}'),

    // grad{w}(loss)(w, x)
    gradient: $ => prec(PREC.POSTFIX, seq(
      field('operator', choice('grad', 'value_and_grad')),
      token.immediate('{'), field('parameter', $.identifier), '}',
      token.immediate('('), field('function', choice($.identifier, $.qualified)), ')',
      field('arguments', $.arguments),
    )),

    arguments: $ => seq(token.immediate('('), optional(commaSep1(choice($.named_argument, $._expression))), optional(','), ')'),

    named_argument: $ => seq(field('name', $.identifier), '=', field('value', $._expression)),

    // x[i=0 j=pick]
    selection: $ => prec(PREC.POSTFIX, seq(field('value', $._expression), '[', repeat1(seq($.select, optional(','))), ']')),
    select: $ => seq($._index, '=', field('position', $._expression)),

    // p[5:10] in x{p[5:10]}
    slice: $ => seq($._index, '[', optional(field('from', $._expression)), ':', optional(field('to', $._expression)), ']'),

    // x{old → new}, x{(f g) → e}, x{e → (f<4 g)} and x{p[5:10]}
    rename: $ => prec(PREC.POSTFIX, seq(field('value', $._expression), field('indices', $.index_list))),

    member: $ => prec(PREC.POSTFIX, seq(field('value', $._expression), '.', field('name', $.identifier))),

    parenthesized: $ => seq('(', $._expression, ')'),
    tuple: $ => seq('(', $._expression, repeat1(seq(',', $._expression)), ')'),

    // [d: 1, 2] and [i d: [1, 2], [3, 4]]
    array: $ => seq('[', repeat1($._index), ':', $._items, ']'),
    row: $ => seq('[', $._items, ']'),
    _items: $ => seq(commaSep1(choice($._expression, $.row)), optional(',')),

    // ---- names ----

    // muon.adam is adam of muon.tensy.
    qualified: $ => seq(field('module', $.identifier), '.', field('name', $.identifier)),

    _index: $ => alias($.identifier, $.index),
    group: $ => seq('(', repeat1(choice($._index, alias($.sized, $.bound))), ')'),
    _name_or_group: $ => choice($._index, $.group),

    comment: $ => /#.*/,
    number: $ => /\d+(\.\d+)?([eE][+-]?\d+)?/,
    identifier: $ => /\p{L}[\p{L}\p{N}_]*['"]*/,
    ellipsis: $ => '...',
  },
});
