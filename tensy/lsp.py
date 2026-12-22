"""Stdio Language Server Protocol (LSP) server for Tensy."""

from __future__ import annotations

from functools import lru_cache
import glob
import json
import os
from pathlib import Path
import sys
from typing import Dict, Optional
from urllib.parse import unquote, urlparse

from .complete import completions
from .hover import definition, document_symbols, highlights, hover
from .infer import Analysis, analyze
from .inspection import inspection_hover
from .parser import parse
from .rename import prepare_rename, rename_symbol

SEVERITY = {"error": 1, "warning": 2, "note": 3}


def read_msg(stream=None) -> Optional[dict]:
    buf = stream or sys.stdin.buffer
    length = None
    while True:
        header = buf.readline()
        if not header:
            return None
        header_str = header.decode("utf-8").strip()
        if not header_str:
            break
        if header_str.lower().startswith("content-length:"):
            length = int(header_str.split(":", 1)[1].strip())
    if length is None:
        return None
    return json.loads(buf.read(length).decode("utf-8"))


def send_msg(message: dict, stream=None) -> None:
    buf = stream or sys.stdout.buffer
    body = json.dumps(dict(message, jsonrpc="2.0")).encode("utf-8")
    buf.write(b"Content-Length: %d\r\n\r\n" % len(body) + body)
    buf.flush()


def path_of(uri: str) -> str:
    if uri.startswith("file://"):
        return unquote(urlparse(uri).path)
    return uri


def uri_of(path: str) -> str:
    if urlparse(path).scheme:
        return path
    return Path(path).absolute().as_uri()


def _group(uri):
    path = path_of(uri)
    return os.path.dirname(path) if path.endswith(".tensy") else uri


def _location(site):
    path, row, start, end = site
    return dict(uri=uri_of(path), range=dict(
        start=dict(line=row, character=start),
        end=dict(line=row, character=end),
    ))


# Only syntax is reusable across edits. Recheck all files against the current
# definitions, including unsaved buffers. The key includes both text and path.
_parse_document = lru_cache(maxsize=64)(parse)


def analyze_doc(uri: str, texts: Dict[str, str]) -> Analysis:
    """Check a .tensy document together with sibling .tensy files in its folder."""
    path = path_of(uri)
    others = {path_of(other_uri): text for other_uri, text in texts.items() if other_uri != uri and _group(other_uri) == _group(uri)}
    folder = os.path.dirname(path)
    if path.endswith(".tensy") and folder and os.path.isdir(folder):
        for other_path in sorted(glob.glob(os.path.join(folder, "*.tensy"))):
            if other_path != path and other_path not in others:
                try:
                    with open(other_path, encoding="utf-8", newline="") as fh:
                        others[other_path] = fh.read()
                except OSError:
                    pass
    files = [(path, texts[uri])] + [
        (p, t) for p, t in sorted(others.items())
    ]
    analysis = analyze(files, parse_file=_parse_document)
    analysis.sources = dict(files)
    return analysis


def _refresh(uri, texts, analyses, out_stream):
    # Check once per change. All queries and diagnostics in the folder must
    # see the same open buffers, including the disk version after a close.
    group = [key for key in texts if _group(key) == _group(uri)]
    if not group:
        return
    analysis = analyze_doc(group[0], texts)
    for key in group:
        analyses[key] = analysis
        publish_diagnostics(key, texts[key], analysis, out_stream)


def publish_diagnostics(uri: str, text: str, analysis: Analysis, out_stream=None) -> None:
    lines = text.splitlines()
    target_path = path_of(uri)
    out = []
    for diag in analysis.diags:
        if diag.path != target_path:
            continue
        row = max(0, min(diag.line - 1, max(len(lines) - 1, 0)))
        line_len = len(lines[row]) if row < len(lines) else 0
        end_col = max(diag.end_col, diag.col + 1)
        if line_len > 0:
            end_col = min(max(end_col, diag.col + 1), line_len)
        out.append(
            dict(
                range=dict(
                    start=dict(line=row, character=diag.col),
                    end=dict(line=row, character=end_col),
                ),
                severity=SEVERITY.get(diag.severity, 1),
                message=diag.message,
                source="tensy",
            )
        )
    send_msg(
        dict(method="textDocument/publishDiagnostics", params=dict(uri=uri, diagnostics=out)),
        stream=out_stream,
    )


def serve(in_stream=None, out_stream=None) -> int:
    texts: Dict[str, str] = {}
    analyses: Dict[str, Analysis] = {}
    while (request := read_msg(in_stream)) is not None:
        method = request.get("method")
        params = request.get("params") or {}
        if method == "initialize":
            capabilities = dict(
                hoverProvider=True,
                definitionProvider=True,
                referencesProvider=True,
                documentHighlightProvider=True,
                documentSymbolProvider=True,
                renameProvider=dict(prepareProvider=True),
                completionProvider=dict(triggerCharacters=[".", "{", "[", ":", "*"]),
                textDocumentSync=dict(openClose=True, change=1, save=dict(includeText=True)),
            )
            send_msg(dict(id=request["id"], result=dict(capabilities=capabilities)), out_stream)
        elif method == "shutdown":
            send_msg(dict(id=request["id"], result=None), out_stream)
        elif method == "exit":
            return 0
        elif method == "textDocument/didOpen":
            doc = params["textDocument"]
            texts[doc["uri"]] = doc["text"]
            _refresh(doc["uri"], texts, analyses, out_stream)
        elif method == "textDocument/didChange":
            uri = params["textDocument"]["uri"]
            texts[uri] = params["contentChanges"][-1]["text"]
            _refresh(uri, texts, analyses, out_stream)
        elif method == "textDocument/didSave":
            uri = params["textDocument"]["uri"]
            if "text" in params and params["text"] is not None:
                texts[uri] = params["text"]
            if uri in texts:
                _refresh(uri, texts, analyses, out_stream)
        elif method == "textDocument/didClose":
            uri = params["textDocument"]["uri"]
            texts.pop(uri, None)
            analyses.pop(uri, None)
            send_msg(dict(method="textDocument/publishDiagnostics", params=dict(uri=uri, diagnostics=[])), out_stream)
            _refresh(uri, texts, analyses, out_stream)
        elif method == "textDocument/hover":
            uri, pos = params["textDocument"]["uri"], params["position"]
            md = hover(analyses[uri], path_of(uri), texts[uri], pos["line"], pos["character"]) if uri in analyses else ""
            if md:
                md += inspection_hover(analyses[uri], path_of(uri), pos["line"], pos["character"])
            res = dict(contents=dict(kind="markdown", value=md)) if md else None
            send_msg(dict(id=request["id"], result=res), out_stream)
        elif method == "textDocument/definition":
            uri, pos = params["textDocument"]["uri"], params["position"]
            found = definition(analyses[uri], path_of(uri), texts[uri], pos["line"], pos["character"]) if uri in analyses else None
            send_msg(dict(id=request["id"], result=_location(found) if found else None), out_stream)
        elif method == "textDocument/references":
            uri, pos = params["textDocument"]["uri"], params["position"]
            analysis = analyses.get(uri)
            match = analysis and analysis.symbols.at(path_of(uri), pos["line"], pos["character"])
            include = params.get("context", {}).get("includeDeclaration", False)
            sites = analysis.symbols.references(match[1], include) if match else []
            send_msg(dict(id=request["id"], result=[_location(site) for site in sites]), out_stream)
        elif method == "textDocument/documentHighlight":
            uri, pos = params["textDocument"]["uri"], params["position"]
            spans = highlights(analyses[uri], path_of(uri), texts[uri], pos["line"], pos["character"]) if uri in analyses else []
            res = [
                dict(
                    range=dict(start=dict(line=row, character=s), end=dict(line=row, character=e)),
                    kind=1,
                )
                for row, s, e in spans
            ]
            send_msg(dict(id=request["id"], result=res), out_stream)
        elif method == "textDocument/documentSymbol":
            uri = params["textDocument"]["uri"]
            res = document_symbols(analyses[uri], path_of(uri)) if uri in analyses else []
            send_msg(dict(id=request["id"], result=res), out_stream)
        elif method == "textDocument/completion":
            uri, pos = params["textDocument"]["uri"], params["position"]
            items = completions(analyses[uri], path_of(uri), texts[uri], pos["line"], pos["character"]) if uri in analyses else []
            send_msg(dict(id=request["id"], result=dict(isIncomplete=False, items=items)), out_stream)
        elif method == "textDocument/prepareRename":
            uri, pos = params["textDocument"]["uri"], params["position"]
            res = prepare_rename(analyses[uri], path_of(uri), texts[uri], pos["line"], pos["character"]) if uri in analyses else None
            send_msg(dict(id=request["id"], result=res), out_stream)
        elif method == "textDocument/rename":
            uri, pos = params["textDocument"]["uri"], params["position"]
            new_name = params.get("newName", "")
            if uri not in analyses:
                send_msg(dict(id=request["id"], result=None), out_stream)
            else:
                edits_by_path, err = rename_symbol(analyses[uri], path_of(uri), texts[uri], pos["line"], pos["character"], new_name)
                if err is not None or edits_by_path is None:
                    send_msg(dict(id=request["id"], error=dict(code=-32602, message=err or "rename failed")), out_stream)
                else:
                    changes = {}
                    for edit_path, spans in edits_by_path.items():
                        unique_spans = sorted(set(spans))
                        changes[uri_of(edit_path)] = [
                            dict(
                                range=dict(
                                    start=dict(line=row, character=s),
                                    end=dict(line=row, character=e),
                                ),
                                newText=new_name,
                            )
                            for row, s, e in unique_spans
                        ]
                    send_msg(dict(id=request["id"], result=dict(changes=changes)), out_stream)
        elif "id" in request and method:
            send_msg(dict(id=request["id"], result=None), out_stream)
    return 0
