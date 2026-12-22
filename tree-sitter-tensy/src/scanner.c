#include "tree_sitter/parser.h"
#include <stdbool.h>
#include <stdint.h>
#include <stdlib.h>

enum TokenType {
  NEWLINE,
  INDENT,
  DEDENT,
  SKIP_NL,
};

#define MAX_INDENT_STACK 64

typedef struct {
  uint16_t indents[MAX_INDENT_STACK];
  uint8_t len;
  uint8_t queued_dedents;
} Scanner;

void *tree_sitter_tensy_external_scanner_create(void) {
  Scanner *s = (Scanner *)calloc(1, sizeof(Scanner));
  if (s) {
    s->indents[0] = 0;
    s->len = 1;
    s->queued_dedents = 0;
  }
  return s;
}

void tree_sitter_tensy_external_scanner_destroy(void *p) {
  free(p);
}

unsigned tree_sitter_tensy_external_scanner_serialize(void *p, char *buf) {
  Scanner *s = (Scanner *)p;
  if (!s) return 0;
  unsigned n = 0;
  buf[n++] = (char)s->len;
  buf[n++] = (char)s->queued_dedents;
  for (uint8_t i = 0; i < s->len && n + 2 <= TREE_SITTER_SERIALIZATION_BUFFER_SIZE; i++) {
    buf[n++] = (char)(s->indents[i] & 0xFF);
    buf[n++] = (char)((s->indents[i] >> 8) & 0xFF);
  }
  return n;
}

void tree_sitter_tensy_external_scanner_deserialize(void *p, const char *buf, unsigned len) {
  Scanner *s = (Scanner *)p;
  if (!s) return;
  s->indents[0] = 0;
  s->len = 1;
  s->queued_dedents = 0;
  if (len < 2) return;
  uint8_t count = (uint8_t)buf[0];
  uint8_t queued = (uint8_t)buf[1];
  if (count == 0 || count > MAX_INDENT_STACK) count = 1;
  if (2 + (unsigned)count * 2 > len) count = 1;
  s->len = count;
  s->queued_dedents = queued;
  for (uint8_t i = 0; i < count; i++) {
    uint8_t lo = (uint8_t)buf[2 + i * 2];
    uint8_t hi = (uint8_t)buf[3 + i * 2];
    s->indents[i] = (uint16_t)(lo | ((uint16_t)hi << 8));
  }
}

// Peek ahead past blank lines and deeper/equal-indent comments (without moving mark_end)
// to queue any DEDENTs right at the end of the closing statement — BEFORE blank lines or
// shallower-indent section comments (so blocks never swallow following comments).
static void queue_dedents_after_newline(Scanner *s, TSLexer *lexer) {
  if (s->len <= 1) return;
  uint16_t top = s->indents[s->len - 1];
  uint16_t next_indent = 0;
  for (;;) {
    next_indent = 0;
    while (lexer->lookahead == ' ' || lexer->lookahead == '\t' || lexer->lookahead == '\f') {
      if (lexer->lookahead == '\t') {
        next_indent += 4;
      } else if (lexer->lookahead == ' ') {
        next_indent += 1;
      }
      lexer->advance(lexer, false);
    }
    if (lexer->lookahead == '\r') {
      lexer->advance(lexer, false);
    }
    if (lexer->lookahead == '\n') {
      lexer->advance(lexer, false);
      continue;
    }
    if (lexer->lookahead == '#') {
      if (next_indent < top) {
        // Shallower comment (e.g. col-0 section header): close blocks before it!
        break;
      }
      while (lexer->lookahead != '\n' && lexer->lookahead != '\r' && !lexer->eof(lexer)) {
        lexer->advance(lexer, false);
      }
      if (lexer->lookahead == '\r') lexer->advance(lexer, false);
      if (lexer->lookahead == '\n') lexer->advance(lexer, false);
      continue;
    }
    if (lexer->eof(lexer)) {
      next_indent = 0;
      break;
    }
    break;
  }
  while (s->len > 1 && next_indent < s->indents[s->len - 1]) {
    s->len--;
    s->queued_dedents++;
  }
}

bool tree_sitter_tensy_external_scanner_scan(
    void *payload, TSLexer *lexer, const bool *valid_symbols) {
  Scanner *s = (Scanner *)payload;
  if (!s) return false;

  // Error recovery guard: when parser is recovering, all externals become valid at once.
  if (valid_symbols[NEWLINE] && valid_symbols[INDENT] && valid_symbols[DEDENT]) {
    return false;
  }

  // Emit any queued zero-width DEDENTs immediately at the end of the last statement.
  if (s->queued_dedents > 0 && valid_symbols[DEDENT]) {
    s->queued_dedents--;
    lexer->mark_end(lexer);
    lexer->result_symbol = DEDENT;
    return true;
  }

  bool at_col0 = (lexer->get_column(lexer) == 0);

  // Skip horizontal spaces/tabs while measuring indentation if at col 0.
  uint16_t indent = 0;
  while (lexer->lookahead == ' ' || lexer->lookahead == '\t' || lexer->lookahead == '\f') {
    if (lexer->lookahead == '\t') {
      indent += 4;
    } else if (lexer->lookahead == ' ') {
      indent += 1;
    }
    lexer->advance(lexer, true);
  }

  // Comment: let extras handle $.comment without altering indentation state.
  if (lexer->lookahead == '#') {
    return false;
  }

  // Newline (`\r?\n`):
  if (lexer->lookahead == '\n' || lexer->lookahead == '\r') {
    if (lexer->lookahead == '\r') {
      lexer->advance(lexer, true);
    }
    if (lexer->lookahead == '\n') {
      lexer->advance(lexer, true);
    }
    lexer->mark_end(lexer);
    if (valid_symbols[NEWLINE] && !at_col0) {
      queue_dedents_after_newline(s, lexer);
      lexer->result_symbol = NEWLINE;
      return true;
    }
    if (valid_symbols[SKIP_NL]) {
      lexer->result_symbol = SKIP_NL;
      return true;
    }
    return false;
  }

  // End of file: close statement with NEWLINE, then unwind all active blocks with DEDENT.
  if (lexer->eof(lexer)) {
    if (valid_symbols[NEWLINE] && !at_col0) {
      lexer->mark_end(lexer);
      while (s->len > 1) {
        s->len--;
        s->queued_dedents++;
      }
      lexer->result_symbol = NEWLINE;
      return true;
    }
    if (valid_symbols[DEDENT] && s->len > 1) {
      s->len--;
      lexer->mark_end(lexer);
      lexer->result_symbol = DEDENT;
      return true;
    }
    return false;
  }

  // Real code token at start of a line: compare indent against stack top.
  if (at_col0) {
    uint16_t top = s->indents[s->len - 1];
    if (indent > top && valid_symbols[INDENT]) {
      if (s->len < MAX_INDENT_STACK) {
        s->indents[s->len++] = indent;
      }
      lexer->mark_end(lexer);
      lexer->result_symbol = INDENT;
      return true;
    }
    if (indent < top && valid_symbols[DEDENT] && s->len > 1) {
      s->len--;
      lexer->mark_end(lexer);
      lexer->result_symbol = DEDENT;
      return true;
    }
  }

  return false;
}
