"""Optional fixtures that stub or pool the editor HTTP server and shrink default sessions.

Re-exported by ``tests/conftest.py``; modules opt in via ``pytest.mark.usefixtures``.
Tests of server start-up or shutdown omit both server fixtures.
"""

from __future__ import annotations

import pytest


class StubServer:
    host, port = "127.0.0.1", 0

    def __init__(self, widget):
        pass

    def start(self):
        pass

    def close(self):
        pass


class _CurrentWidget:
    def __init__(self, widget):
        self.serve(widget)

    def serve(self, widget):
        object.__setattr__(self, "_served", widget)

    def __getattr__(self, name):
        return getattr(self._served, name)

    def __setattr__(self, name, value):
        setattr(self._served, name, value)


@pytest.fixture(scope="module")
def stub_editor_server():
    from superglm.editor import widget as widget_module

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(widget_module, "EditorAppServer", StubServer)
        yield


@pytest.fixture(scope="module")
def pooled_editor_server():
    """Reuse real HTTP servers across widgets in a module, returning each to the pool on close."""
    from superglm.editor import widget as widget_module

    real = widget_module.EditorAppServer
    running, idle = [], []

    class PooledServer:
        def __init__(self, widget):
            if idle:
                self._current, self._server = idle.pop()
                self._current.serve(widget)
            else:
                self._current = _CurrentWidget(widget)
                self._server = real(self._current)
                self._server.start()
                running.append(self._server)
            self.host, self.port, self.app = self._server.host, self._server.port, self._server.app
            self._open = True

        def start(self):
            pass

        def close(self):
            if self._open:
                self._open = False
                self._current.serve(None)
                idle.append((self._current, self._server))

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(widget_module, "EditorAppServer", PooledServer)
        yield
    for server in running:  # ask every server to stop before waiting for the first
        server._server.should_exit = True
    for server in running:
        server.close()


@pytest.fixture(scope="module")
def compact_editor_sessions():
    """Default ``EditorSession.from_model`` to ``with_se=False`` and ``n_points=50``."""
    from superglm.editor import EditorSession

    from_model = EditorSession.from_model.__func__

    def compact(cls, *args, **kwargs):
        return from_model(cls, *args, **{"with_se": False, "n_points": 50, **kwargs})

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(EditorSession, "from_model", classmethod(compact))
        yield
