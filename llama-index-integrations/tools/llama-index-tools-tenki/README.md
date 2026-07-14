# Tenki Sandbox Tool

This tool runs code and shell commands, and reads/writes files, inside an
isolated [Tenki](https://tenki.cloud) cloud microVM sandbox instead of on the
host machine. It is a safe execution backend for agents: arbitrary code the
agent writes runs in a disposable remote sandbox, not on your machine.

## Setup

```bash
pip install llama-index-tools-tenki
```

Set your Tenki API key (create one at https://tenki.cloud/docs/sandbox/sdk):

```bash
export TENKI_API_KEY=<your_api_key>
```

## Usage

```python
from llama_index.tools.tenki import TenkiToolSpec
from llama_index.core.agent.workflow import FunctionAgent
from llama_index.llms.openai import OpenAI

tenki_spec = TenkiToolSpec()  # reads TENKI_API_KEY from the environment

agent = FunctionAgent(
    tools=tenki_spec.to_tool_list(),
    llm=OpenAI(model="gpt-4.1"),
)

resp = await agent.run(
    "Write and run a Python function that returns the volume of a sphere "
    "with radius 4.3cm, then tell me the result."
)
print(resp)

tenki_spec.close()  # terminate the sandbox when done
```

You can also call the tools directly:

```python
tenki_spec = TenkiToolSpec()
print(tenki_spec.run_code("print(2 + 2)"))
print(tenki_spec.run_command("ls -la"))
tenki_spec.write_file("/home/tenki/hello.py", "print('hi')")
print(tenki_spec.run_command("python3 hello.py"))
tenki_spec.close()
```

The tools available are:

- `run_code`: execute Python 3 code in the sandbox and return stdout/stderr/exit code.
- `run_command`: run a shell command (`bash -lc`) in the sandbox.
- `read_file`: read a UTF-8 text file from the sandbox.
- `write_file`: write a UTF-8 text file to the sandbox.

A sandbox is created lazily on the first tool call and reused for the lifetime
of the `TenkiToolSpec` instance. Call `close()` to terminate it.

If your account has a single workspace and project, the scope is resolved
automatically. Otherwise pass `project_id` (and optionally `workspace_id`):

```python
tenki_spec = TenkiToolSpec(project_id="...", workspace_id="...")
```

This loader is designed to be used as a way to load tools into an agent.
