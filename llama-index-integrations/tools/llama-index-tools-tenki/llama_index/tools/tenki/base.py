"""Tenki cloud sandbox tool spec."""

import textwrap
import threading
from typing import Any, Callable, Optional

from llama_index.core.tools.tool_spec.base import BaseToolSpec

DEFAULT_WORKING_DIRECTORY = "/home/tenki"


def _prepare_python_code(code: str) -> str:
    """
    Normalize LLM-supplied Python before ``python3 -c``.

    Models routinely wrap code in markdown fences or emit it indented; both are
    a SyntaxError to the interpreter. Strip a leading ```/```python fence (and
    its closing fence) and dedent.
    """
    stripped = code.strip()
    if stripped.startswith("```"):
        lines = stripped.splitlines()[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        code = "\n".join(lines)
    return textwrap.dedent(code).strip()


class TenkiToolSpec(BaseToolSpec):
    """
    Tenki cloud sandbox tool spec.

    Runs Python code and shell commands inside an isolated Tenki microVM
    sandbox, and reads/writes files in it, instead of executing on the host
    machine. A sandbox is created lazily on first use and reused across calls.

    Requires a Tenki API key: set the ``TENKI_API_KEY`` environment variable or
    pass ``api_key``. Create one at https://tenki.cloud/docs/sandbox/sdk.
    """

    spec_functions = [
        "run_code",
        "run_command",
        "read_file",
        "write_file",
    ]

    def __init__(
        self,
        api_key: Optional[str] = None,
        working_directory: str = DEFAULT_WORKING_DIRECTORY,
        command_timeout: int = 60,
        max_read_chars: int = 100_000,
        sandbox_name: Optional[str] = None,
        project_id: Optional[str] = None,
        workspace_id: Optional[str] = None,
        client: Optional[Any] = None,
    ) -> None:
        if client is None:
            try:
                from tenki_sandbox import Client
            except ImportError:
                raise ImportError(
                    "`tenki-sandbox` not installed. Install it with "
                    "`pip install tenki-sandbox` (requires Python 3.10+)."
                )
            client = Client(auth_token=api_key)
        self._client = client
        self._working_directory = working_directory
        self._command_timeout = command_timeout
        self._max_read_chars = max_read_chars
        self._sandbox_name = sandbox_name
        self._project_id = project_id
        self._workspace_id = workspace_id
        self._sandbox: Optional[Any] = None
        self._lock = threading.Lock()

    def _resolve_scope(self) -> None:
        """
        Fill in project/workspace ids from the account when unambiguous.

        Tenki's ``create`` requires a project scope; when the caller didn't pass
        one, auto-select it if the account has exactly one workspace and project.
        """
        if self._project_id is not None:
            return
        identity = self._client.who_am_i()
        workspaces = list(identity.workspaces or [])
        if self._workspace_id is not None:
            workspaces = [w for w in workspaces if w.id == self._workspace_id]
        workspace = self._require_single(workspaces, "workspace", "workspace_id")
        project = self._require_single(
            list(workspace.projects or []), "project", "project_id"
        )
        self._workspace_id = workspace.id
        self._project_id = project.id

    @staticmethod
    def _require_single(items: list, kind: str, param: str) -> Any:
        if len(items) != 1:
            raise ValueError(
                f"Could not auto-select a Tenki {kind}; pass {param}. "
                f"Found: {[(i.id, i.name) for i in items]}"
            )
        return items[0]

    def _get_sandbox(self) -> Any:
        # Double-checked locking: concurrent tool calls (async agent dispatching
        # tools in parallel threads) must not each create a sandbox and leak all
        # but one.
        if self._sandbox is None:
            with self._lock:
                if self._sandbox is None:
                    self._resolve_scope()
                    self._sandbox = self._client.create(
                        name=self._sandbox_name,
                        project_id=self._project_id,
                        workspace_id=self._workspace_id,
                    )
        return self._sandbox

    def _guarded(self, fn: Callable[[Any], str]) -> str:
        """
        Run ``fn`` against a live sandbox, surfacing failures as text.

        A scope/config error from sandbox creation raises loudly (developer must
        fix it). An operation failure — timeout, transport error, or a sandbox
        Tenki terminated between calls — is handed back to the agent as text
        (not raised into its loop).
        """
        sandbox = self._get_sandbox()
        try:
            return fn(sandbox)
        except Exception as e:
            self._discard_if_dead(sandbox)
            return f"Error: {type(e).__name__}: {e}"

    def _discard_if_dead(self, sandbox: Any) -> None:
        """
        Drop the cached sandbox only if it actually died.

        A command timeout or transient transport error leaves the sandbox
        RUNNING with its files/state intact — keep reusing it. Only when Tenki
        has terminated it (idle/max-duration) do we drop it so the next call
        creates a fresh one. Probes live state via ``get``; treats an
        unreachable sandbox as dead.
        """
        try:
            alive = self._client.get(sandbox.id).state == "RUNNING"
        except Exception:
            alive = False
        if not alive:
            with self._lock:
                if self._sandbox is sandbox:
                    self._sandbox = None

    def _exec_and_format(self, method: str, *args: str) -> str:
        return self._guarded(
            lambda sb: self._format(
                getattr(sb, method)(
                    *args,
                    cwd=self._working_directory,
                    timeout=self._command_timeout,
                )
            )
        )

    def run_code(self, code: str) -> str:
        """
        Execute Python 3 code inside the Tenki sandbox and return its output.

        Pass complete, self-contained Python source as ``code`` and import any
        libraries you need. Returns the exit code, stdout and stderr; read them,
        fix any errors, and retry. It is not possible to return graphics — save
        those to a file and tell the user.
        """
        return self._exec_and_format(
            "exec", "python3", "-c", _prepare_python_code(code)
        )

    def run_command(self, command: str) -> str:
        """
        Run a shell command inside the Tenki sandbox and return its output.

        ``command`` is executed with ``bash -lc`` in the sandbox working
        directory. Returns the exit code, stdout and stderr.
        """
        return self._exec_and_format("shell", command)

    def read_file(self, path: str) -> str:
        """Read and return the UTF-8 text contents of ``path`` inside the sandbox."""

        def _read(sb: Any) -> str:
            text = sb.fs.read_text(path)
            if len(text) > self._max_read_chars:
                return (
                    text[: self._max_read_chars]
                    + f"\n\n[truncated: file has {len(text)} characters, "
                    f"showing first {self._max_read_chars}]"
                )
            return text

        return self._guarded(_read)

    def write_file(self, path: str, content: str) -> str:
        """Write ``content`` as UTF-8 text to ``path`` inside the sandbox, overwriting it."""

        def _write(sb: Any) -> str:
            sb.fs.write_text(path, content)
            return f"Wrote {len(content)} characters to {path}"

        return self._guarded(_write)

    def close(self) -> None:
        """Terminate the sandbox if one was created."""
        # Drop the reference first, so a raising close() can't leave a stale
        # handle that later calls would keep reusing.
        sandbox, self._sandbox = self._sandbox, None
        if sandbox is not None:
            sandbox.close()

    @staticmethod
    def _format(result: Any) -> str:
        return (
            f"Exit code: {result.exit_code}\n"
            f"StdOut:\n{result.stdout_text}\n"
            f"StdErr:\n{result.stderr_text}"
        )
