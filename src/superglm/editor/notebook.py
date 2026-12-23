"""The editor inside a notebook cell, without a local server.

``EditorWidget`` normally serves its page from a local HTTP server, which the
browser can reach only when it runs on the kernel's machine. On a hosted
notebook such as Databricks the browser is elsewhere, so this mode carries
the page's requests over the notebook's own widget messages instead
(anywidget), and runs each one through the same FastAPI app the local server
uses, in process, so every route and its checks are shared.

Two pieces of prior art set the method. jupyter-ws-tunnel (MIT) serves one
ASGI app either over a socket or over a widget comm; here the comm carries
plain request/response pairs. Calling the ASGI app in process follows the
ASGI 3 HTTP specification, as httpx's ``ASGITransport`` does. The page's ES
modules load from blob URLs with their relative import specifiers rewritten
to those URLs, the technique of packagemap-polyfill, which became
es-module-shims; the browser's own module loader still links them, so the
module graph must be acyclic, which :func:`pack_modules` checks.
"""

from __future__ import annotations

import asyncio
import functools
import json
import logging
import os
import posixpath
import re
import threading
from collections.abc import Callable, Mapping
from typing import Any
from urllib.parse import unquote

from superglm.editor.assets import read_app_asset

_LOGGER = logging.getLogger(__name__)

REQUEST = "superglm.request"
RESPONSE = "superglm.response"
CHANGED = "superglm.changed"

# One widget can show in several outputs, each with its own copy of the session. After a
# POST route in this set succeeds, Python tells every view to re-read the session. The other
# routes only read or start a job; a job that changes what the views show sends its own
# notice when it publishes (EditorWidget._notify_changed). Every POST route is in exactly
# one of the two sets.
CHANGE_ROUTES = frozenset(
    {
        "/term",
        "/select",
        "/op",
        "/drag",
        "/control",
        "/control_count",
        "/refit_offset",
        "/reorder_levels",
        "/revert_to_original",
        "/stage",
        "/set_unseen",
        "/note",
    }
)
READ_ROUTES = frozenset(
    {
        "/metrics",
        "/summary",
        "/report",
        "/rating_table",
        "/free_levels",
        "/rule_cost",
        "/unsmoothed",
        "/export_file",
        "/open_directory",
        "/save_directory",
        "/profile_distribution/start",
        "/refit_pending",
        "/job_start",
        "/job_status",
        "/job_cancel",
        "/distribution",
        "/risk",
        "/risk_row",
    }
)
MODULE_PREFIX = "superglm-module:"
ENTRY_MODULE = "main.js"
HOST_MODULE = "api/notebook_host.js"

# Databricks caps one widget message at 5 MB; a reply is sent in parts well
# under that, leaving room for a front end that base64-encodes its buffers.
MESSAGE_PART_BYTES = 1 << 20

_SPECIFIER = re.compile(r"""(\b(?:from|import)\s*)(["'])(\.\.?/[^"']+)\2""")
_STYLESHEET = re.compile(r"""<link\s+rel="stylesheet"\s+href="/assets/([^"]+)">""")
_SCRIPT = re.compile(r"<script\b[^>]*>.*?</script\b[^>]*>\s*", re.S | re.I)
_HEAD = re.compile(r"<head\b[^>]*>", re.I)
_JSDOC = re.compile(r"\s*/\*(?=\*).*?\*/", re.S)
_NOTICE = re.compile(r"copyright|©|licen[cs]e|spdx|@preserve", re.I)


def pack_modules(sources: Mapping[str, str], entry: str = ENTRY_MODULE) -> list[dict[str, str]]:
    """Return the modules ``entry`` reaches, each after the modules it imports.

    Every relative import specifier is rewritten to ``superglm-module:<path>``,
    which the page loader replaces with that module's blob URL. A missing
    module or an import cycle raises ``ValueError``: blob URLs exist only once
    their source is final, so a cycle cannot be linked this way.
    """
    order: list[dict[str, str]] = []
    state: dict[str, str] = {}

    def resolve(importer: str, specifier: str) -> str:
        path = posixpath.normpath(posixpath.join(posixpath.dirname(importer), specifier))
        if path not in sources:
            raise ValueError(f"{importer} imports {specifier!r}, which is not an editor module.")
        return path

    def visit(path: str, chain: tuple[str, ...]) -> None:
        if state.get(path) == "done":
            return
        if state.get(path) == "open":
            cycle = " -> ".join((*chain[chain.index(path) :], path))
            raise ValueError(f"The editor's modules import each other in a cycle: {cycle}.")
        state[path] = "open"
        source = sources[path]
        for match in _SPECIFIER.finditer(source):
            visit(resolve(path, match.group(3)), (*chain, path))
        rewritten = _SPECIFIER.sub(
            lambda match: (
                f"{match.group(1)}{match.group(2)}{MODULE_PREFIX}"
                f"{resolve(path, match.group(3))}{match.group(2)}"
            ),
            source,
        )
        state[path] = "done"
        order.append({"path": path, "source": rewritten})

    if entry not in sources:
        raise ValueError(f"The editor has no module {entry!r}.")
    visit(entry, ())
    return order


# The frame shares the notebook's origin, where the local server's page had
# an origin of its own, so the page admits only its own modules (blob URLs):
# markup injected through a label could run no inline script or handler.
PAGE_POLICY = '<meta http-equiv="Content-Security-Policy" content="script-src blob:">'


def page_html(index_html: str, read: Callable[[str], str]) -> str:
    """The editor page with its stylesheets inline and its scripts removed.

    The loader writes this into a frame, sets the theme the page's inline
    script would have set, and then runs the modules itself. The page's
    first element is :data:`PAGE_POLICY`; a page without a ``<head>`` to
    carry it raises ``ValueError``.
    """
    inlined = _STYLESHEET.sub(
        lambda match: f'<style data-asset="{match.group(1)}">\n{read(match.group(1))}</style>',
        index_html,
    )
    page, heads = _HEAD.subn(
        lambda match: f"{match.group(0)}{PAGE_POLICY}", _SCRIPT.sub("", inlined)
    )
    if heads != 1:
        raise ValueError(f"The editor page needs one <head> for its script policy; it has {heads}.")
    return page


def _runtime_source(source: str) -> str:
    """Omit leading JSDoc, retaining notices and line numbers for the debugger.

    The widget sends every module in one message. Leave module documentation
    and types in the source files. Stop at the first other token so a template
    containing text that looks like a comment stays intact.
    """
    check = "// @ts-check\n"
    start = end = len(check) if source.startswith(check) else 0
    while (doc := _JSDOC.match(source, end)) and not _NOTICE.search(doc[0]):
        end = doc.end()
    if start == end:
        return source
    return source[:start] + "\n" * source.count("\n", start, end) + source[end:]


def app_bundle() -> dict[str, Any]:
    """The editor page and its modules, as the notebook loader receives them."""

    # One line ending, so a checkout that writes CRLF sends the same bundle as any other.
    def read(path: str) -> str:
        return read_app_asset(path).decode("utf-8").replace("\r\n", "\n")

    sources: dict[str, str] = {}
    pending = [ENTRY_MODULE]
    while pending:
        path = pending.pop()
        if path in sources:
            continue
        try:
            sources[path] = _runtime_source(read(path))
        except FileNotFoundError:
            continue  # pack_modules names the importer of a missing module
        for match in _SPECIFIER.finditer(sources[path]):
            pending.append(
                posixpath.normpath(posixpath.join(posixpath.dirname(path), match.group(3)))
            )
    return {
        "html": page_html(read("index.html"), read),
        "modules": pack_modules(sources),
        "entry": ENTRY_MODULE,
    }


async def call_asgi(
    app: Any,
    method: str,
    url: str,
    headers: list[tuple[bytes, bytes]],
    body: bytes,
) -> tuple[int, list[tuple[bytes, bytes]], bytes]:
    """Run one HTTP request through an ASGI app in this process.

    The request body arrives in one message, and ``http.disconnect`` follows
    only once the response is complete, as ASGI 3 specifies for a client that
    stays connected.
    """
    path, _, query = url.partition("?")
    scope = {
        "type": "http",
        "asgi": {"version": "3.0", "spec_version": "2.3"},
        "http_version": "1.1",
        "method": method.upper(),
        "scheme": "http",
        "path": unquote(path),
        "raw_path": path.encode("latin-1"),
        "query_string": query.encode("latin-1"),
        "root_path": "",
        "headers": headers,
        "client": ("127.0.0.1", 0),
        "server": ("127.0.0.1", 0),
    }
    sent_request = False
    complete = asyncio.Event()
    status = 500
    response_headers: list[tuple[bytes, bytes]] = []
    chunks: list[bytes] = []

    async def receive() -> dict[str, Any]:
        nonlocal sent_request
        if not sent_request:
            sent_request = True
            return {"type": "http.request", "body": body, "more_body": False}
        await complete.wait()
        return {"type": "http.disconnect"}

    async def send(message: dict[str, Any]) -> None:
        nonlocal status, response_headers
        if message["type"] == "http.response.start":
            status = int(message["status"])
            response_headers = list(message.get("headers", []))
        elif message["type"] == "http.response.body":
            chunks.append(bytes(message.get("body", b"")))
            if not message.get("more_body", False):
                complete.set()

    await app(scope, receive, send)
    return status, response_headers, b"".join(chunks)


def host_inverts_dark() -> bool:
    """Whether the notebook inverts each output in its dark theme.

    Databricks does, with ``filter: invert(1) saturate(0.5)`` on the frame an
    output renders in; that is not documented, so it is taken from the
    Databricks community's reports and what the frame shows: it prefers dark
    in the dark theme and light in the light one. Other notebooks restyle
    their own page and leave outputs alone.
    """
    return bool(os.environ.get("DATABRICKS_RUNTIME_VERSION"))


@functools.cache
def notebook_view_class() -> type:
    try:
        import anywidget
        import traitlets
    except ImportError as exc:
        raise ImportError(
            "The editor inside a notebook cell needs anywidget. "
            "Install it with: pip install 'superglm[notebook]'"
        ) from exc

    class EditorNotebookView(anywidget.AnyWidget):
        """The notebook-side view: a frame that runs the editor page."""

        _esm = read_app_asset(HOST_MODULE).decode("utf-8")
        bundle = traitlets.Dict().tag(sync=True)
        height = traitlets.Int(720).tag(sync=True)
        # Databricks inverts each output in its dark theme; the page undoes it.
        host_inverts_dark = traitlets.Bool(False).tag(sync=True)

    return EditorNotebookView


class NotebookTransport:
    """Answer an editor page's requests over its widget's messages.

    Requests run on this transport's own event loop thread, as the local
    server's do on uvicorn's, so a long request such as a job-status wait
    never holds the kernel, and FastAPI runs the synchronous route handlers
    in its thread pool as it does behind the server.
    """

    def __init__(self, app: Any, token: str, *, view: Any | None = None):
        self._app = app
        self._token = token.encode("latin-1")
        if view is None:
            view = notebook_view_class()(bundle=app_bundle(), host_inverts_dark=host_inverts_dark())
        self.view = view
        self._loop = asyncio.new_event_loop()
        self._thread = threading.Thread(
            target=self._run_loop,
            name=f"superglm-editor-notebook-{id(self):x}",
            daemon=True,
        )
        self._thread.start()
        self._closed = False
        self.view.on_msg(self._on_message)

    def _run_loop(self) -> None:
        try:
            self._loop.run_forever()
        finally:
            self._loop.close()

    def _on_message(self, _view: Any, content: Any, _buffers: Any = None) -> None:
        if self._closed or not isinstance(content, dict) or content.get("type") != REQUEST:
            return
        asyncio.run_coroutine_threadsafe(self._answer(content), self._loop)

    async def _answer(self, content: dict[str, Any]) -> None:
        request_id = content.get("id")
        try:
            headers = [
                (str(name).lower().encode("latin-1"), str(value).encode("latin-1"))
                for name, value in content.get("headers") or []
                if str(name).lower() != "x-superglm-editor-token"
            ]
            headers.append((b"x-superglm-editor-token", self._token))
            body = content.get("body")
            status, response_headers, payload = await call_asgi(
                self._app,
                str(content.get("method", "GET")),
                str(content.get("url", "/")),
                headers,
                b"" if body is None else str(body).encode("utf-8"),
            )
            named = [
                [name.decode("latin-1"), value.decode("latin-1")]
                for name, value in response_headers
            ]
        except Exception:
            _LOGGER.exception("Unhandled SuperGLM notebook editor request error.")
            status = 500
            named = [["content-type", "application/json"]]
            payload = json.dumps({"error": "internal editor error"}).encode("utf-8")
        self._reply(request_id, status, named, payload)
        path = str(content.get("url", "/")).partition("?")[0]
        if str(content.get("method", "GET")).upper() == "POST" and path in CHANGE_ROUTES:
            if status < 400:
                self.notify_changed(request_id)

    def notify_changed(self, origin: Any = None) -> None:
        """Tell every view the session changed; the views that did not send
        ``origin`` re-read it. A job's change has no origin, so every view
        re-reads, its starter's included."""
        if not self._closed:
            self.view.send({"type": CHANGED, "origin": origin})

    def _reply(
        self, request_id: Any, status: int, headers: list[list[str]], payload: bytes
    ) -> None:
        parts = max(1, -(-len(payload) // MESSAGE_PART_BYTES))
        for part in range(parts):
            chunk = payload[part * MESSAGE_PART_BYTES : (part + 1) * MESSAGE_PART_BYTES]
            message = {
                "type": RESPONSE,
                "id": request_id,
                "status": status,
                "headers": headers,
                "part": part,
                "parts": parts,
            }
            self.view.send(message, buffers=[chunk])

    def mimebundle(self) -> dict[str, Any]:
        """The display data that shows this transport's view.

        A closed view has no model left to show, so it displays as text.
        """
        if self._closed:
            return {"text/plain": "SuperGLM editor (closed)"}
        own = getattr(self.view, "_repr_mimebundle_", None)
        if callable(own):
            data = own()
            if isinstance(data, tuple):
                data = data[0]
            if data:
                return dict(data)
        # ipywidgets 7 displays through _ipython_display_; its view is the
        # same widget-view MIME type, which carries only the model id.
        return {
            "text/plain": "SuperGLM editor",
            "application/vnd.jupyter.widget-view+json": {
                "version_major": 2,
                "version_minor": 0,
                "model_id": self.view.model_id,
            },
        }

    def close(self) -> None:
        """Stop answering requests and close the view.

        Returns at once. The loop cancels the requests still running and
        stops once they have finished, so their handlers' worker threads
        are released; a handler blocked in a job-status wait finishes when
        the job stops or the wait times out.
        """
        if self._closed:
            return
        self._closed = True
        asyncio.run_coroutine_threadsafe(self._shutdown(), self._loop)
        close = getattr(self.view, "close", None)
        if callable(close):
            close()

    async def _shutdown(self) -> None:
        current = asyncio.current_task()
        requests = [task for task in asyncio.all_tasks() if task is not current]
        for task in requests:
            task.cancel()
        await asyncio.gather(*requests, return_exceptions=True)
        # The finished requests' done-callbacks stop AnyIO's worker threads.
        await asyncio.sleep(0)
        await self._loop.shutdown_asyncgens()
        self._loop.stop()


__all__ = [
    "CHANGE_ROUTES",
    "READ_ROUTES",
    "NotebookTransport",
    "app_bundle",
    "call_asgi",
    "page_html",
    "pack_modules",
]
