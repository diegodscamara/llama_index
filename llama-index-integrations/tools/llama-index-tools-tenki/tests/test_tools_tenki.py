import os

import pytest

from llama_index.core.tools.tool_spec.base import BaseToolSpec
from llama_index.tools.tenki import TenkiToolSpec


class FakeResult:
    def __init__(self, exit_code=0, stdout="", stderr=""):
        self.exit_code = exit_code
        self.stdout_text = stdout
        self.stderr_text = stderr


class FakeFS:
    def __init__(self, read_error=None):
        self.files = {}
        self.read_error = read_error

    def write_text(self, path, text, encoding="utf-8"):
        self.files[path] = text

    def read_text(self, path, encoding="utf-8"):
        if self.read_error is not None:
            raise self.read_error
        return self.files[path]


class FakeSandbox:
    def __init__(
        self, exec_error=None, read_error=None, close_error=None, state="RUNNING"
    ):
        self.exec_calls = []
        self.shell_calls = []
        self.closed = False
        self.fs = FakeFS(read_error=read_error)
        self.exec_error = exec_error
        self.close_error = close_error
        self.id = None
        self.state = state

    def exec(self, *argv, cwd=None, timeout=None, **kwargs):
        self.exec_calls.append({"argv": argv, "cwd": cwd, "timeout": timeout})
        if self.exec_error is not None:
            raise self.exec_error
        return FakeResult(exit_code=0, stdout="4\n")

    def shell(self, command, cwd=None, timeout=None, **kwargs):
        self.shell_calls.append({"command": command, "cwd": cwd, "timeout": timeout})
        return FakeResult(exit_code=0, stdout="hello\n")

    def close(self):
        self.closed = True
        if self.close_error is not None:
            raise self.close_error


class FakeProject:
    def __init__(self, id, name):
        self.id = id
        self.name = name


class FakeWorkspace:
    def __init__(self, id, name, projects):
        self.id = id
        self.name = name
        self.projects = projects


class FakeIdentity:
    def __init__(self, workspaces):
        self.workspaces = workspaces


class FakeClient:
    def __init__(self, workspaces=None, sandbox_factory=None):
        self.create_count = 0
        self.create_kwargs = []
        self._sandbox_factory = sandbox_factory or (lambda: FakeSandbox())
        self.sandbox = None  # most recently created sandbox
        self._by_id = {}
        self._workspaces = (
            workspaces
            if workspaces is not None
            else [
                FakeWorkspace(
                    "ws1", "My Workspace", [FakeProject("proj1", "My Project")]
                )
            ]
        )

    def who_am_i(self):
        return FakeIdentity(self._workspaces)

    def create(self, name=None, project_id=None, workspace_id=None):
        self.create_count += 1
        self.create_kwargs.append(
            {"project_id": project_id, "workspace_id": workspace_id}
        )
        sandbox = self._sandbox_factory()
        sandbox.id = f"sb{self.create_count}"
        self._by_id[sandbox.id] = sandbox
        self.sandbox = sandbox
        return sandbox

    def get(self, sandbox_id):
        return self._by_id[sandbox_id]


def test_class():
    names_of_base_classes = [b.__name__ for b in TenkiToolSpec.__mro__]
    assert BaseToolSpec.__name__ in names_of_base_classes


def test_run_code_builds_python_argv_and_formats_output():
    client = FakeClient()
    spec = TenkiToolSpec(client=client, working_directory="/home/tenki")

    out = spec.run_code("print(2 + 2)")

    assert client.sandbox.exec_calls == [
        {"argv": ("python3", "-c", "print(2 + 2)"), "cwd": "/home/tenki", "timeout": 60}
    ]
    assert "Exit code: 0" in out
    assert "4" in out


def test_sandbox_created_once_and_reused():
    client = FakeClient()
    spec = TenkiToolSpec(client=client)

    spec.run_code("print(1)")
    spec.run_command("echo hi")

    assert client.create_count == 1


def test_run_command_uses_shell():
    client = FakeClient()
    spec = TenkiToolSpec(client=client)

    spec.run_command("echo hello")

    assert client.sandbox.shell_calls[0]["command"] == "echo hello"


def test_file_round_trip():
    client = FakeClient()
    spec = TenkiToolSpec(client=client)

    spec.write_file("/home/tenki/note.txt", "content")
    assert spec.read_file("/home/tenki/note.txt") == "content"


def test_close_terminates_and_resets():
    client = FakeClient()
    spec = TenkiToolSpec(client=client)
    spec.run_code("print(1)")

    spec.close()

    assert client.sandbox.closed is True
    # A subsequent call creates a fresh sandbox.
    spec.run_code("print(2)")
    assert client.create_count == 2


def test_to_tool_list_exposes_all_spec_functions():
    spec = TenkiToolSpec(client=FakeClient())
    names = {t.metadata.name for t in spec.to_tool_list()}
    assert names == {"run_code", "run_command", "read_file", "write_file"}


def test_run_code_strips_markdown_fences():
    client = FakeClient()
    spec = TenkiToolSpec(client=client)

    spec.run_code("```python\nprint('x')\n```")

    assert client.sandbox.exec_calls[0]["argv"] == ("python3", "-c", "print('x')")


def test_run_code_dedents_indented_code():
    client = FakeClient()
    spec = TenkiToolSpec(client=client)

    spec.run_code("    print('x')\n    print('y')")

    assert client.sandbox.exec_calls[0]["argv"] == (
        "python3",
        "-c",
        "print('x')\nprint('y')",
    )


def test_operation_error_returned_as_text():
    client = FakeClient(
        sandbox_factory=lambda: FakeSandbox(exec_error=RuntimeError("boom"))
    )
    spec = TenkiToolSpec(client=client)

    out = spec.run_code("print(1)")

    assert out.startswith("Error: RuntimeError: boom")


def test_live_sandbox_kept_after_operation_error():
    # A timeout/transient error on a still-RUNNING sandbox must NOT drop it —
    # dropping would orphan a live, billable sandbox and lose its state.
    sandbox = FakeSandbox(exec_error=TimeoutError("timed out"), state="RUNNING")
    client = FakeClient(sandbox_factory=lambda: sandbox)
    spec = TenkiToolSpec(client=client)

    spec.run_code("print(1)")

    assert spec._sandbox is sandbox  # kept for reuse
    assert client.create_count == 1


def test_dead_sandbox_dropped_and_recreated():
    # Tenki terminated the sandbox between calls (state != RUNNING): drop it so
    # the next call creates a fresh one.
    sandboxes = [
        FakeSandbox(exec_error=RuntimeError("gone"), state="TERMINATED"),
        FakeSandbox(),
    ]
    client = FakeClient(sandbox_factory=lambda: sandboxes.pop(0))
    spec = TenkiToolSpec(client=client)

    first = spec.run_code("print(1)")
    assert first.startswith("Error: RuntimeError: gone")
    assert spec._sandbox is None  # dead sandbox dropped

    second = spec.run_code("print(1)")  # fresh sandbox created
    assert "Exit code: 0" in second
    assert client.create_count == 2


def test_read_file_error_returned_as_text():
    client = FakeClient(
        sandbox_factory=lambda: FakeSandbox(read_error=FileNotFoundError("nope"))
    )
    spec = TenkiToolSpec(client=client)

    out = spec.read_file("/home/tenki/missing.txt")

    assert out == "Error: FileNotFoundError: nope"


def test_read_file_truncates_large_output():
    client = FakeClient()
    spec = TenkiToolSpec(client=client, max_read_chars=50)
    spec.write_file("/home/tenki/big.txt", "a" * 200)

    out = spec.read_file("/home/tenki/big.txt")

    assert out.startswith("a" * 50)
    assert "truncated" in out
    assert "200 characters" in out


def test_close_resets_even_if_close_raises():
    client = FakeClient(
        sandbox_factory=lambda: FakeSandbox(close_error=RuntimeError("close boom"))
    )
    spec = TenkiToolSpec(client=client)
    spec.run_code("print(1)")

    with pytest.raises(RuntimeError, match="close boom"):
        spec.close()

    assert spec._sandbox is None  # no stale handle retained


def test_concurrent_calls_create_single_sandbox():
    import threading
    import time

    def slow_factory():
        time.sleep(0.02)  # widen the create window so a missing lock would race
        return FakeSandbox()

    client = FakeClient(sandbox_factory=slow_factory)
    spec = TenkiToolSpec(client=client)
    barrier = threading.Barrier(8)

    def worker():
        barrier.wait()
        spec.run_code("print(1)")

    threads = [threading.Thread(target=worker) for _ in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert client.create_count == 1


def test_auto_resolves_single_project_scope():
    client = FakeClient()
    spec = TenkiToolSpec(client=client)

    spec.run_code("print(1)")

    assert client.create_kwargs[0] == {"project_id": "proj1", "workspace_id": "ws1"}


def test_explicit_project_id_skips_lookup():
    client = FakeClient()
    spec = TenkiToolSpec(client=client, project_id="explicit-proj")

    spec.run_code("print(1)")

    assert client.create_kwargs[0]["project_id"] == "explicit-proj"


def test_ambiguous_project_raises():
    client = FakeClient(
        workspaces=[
            FakeWorkspace(
                "ws1",
                "My Workspace",
                [FakeProject("p1", "A"), FakeProject("p2", "B")],
            )
        ]
    )
    spec = TenkiToolSpec(client=client)

    with pytest.raises(ValueError, match="project_id"):
        spec.run_code("print(1)")


@pytest.mark.skipif(
    not os.getenv("TENKI_API_KEY") and not os.getenv("TENKI_AUTH_TOKEN"),
    reason="requires a real Tenki API key (TENKI_API_KEY); network integration test",
)
def test_integration_real_sandbox():
    spec = TenkiToolSpec(sandbox_name="llama-index-tenki-test")
    try:
        out = spec.run_code("print(6 * 7)")
        assert "42" in out
        assert "Exit code: 0" in out
    finally:
        spec.close()
