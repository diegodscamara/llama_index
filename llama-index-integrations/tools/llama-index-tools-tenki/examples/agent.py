"""
Minimal example: a FunctionAgent that executes code in a Tenki sandbox.

Requires TENKI_API_KEY and OPENAI_API_KEY in the environment.
Run with: python examples/agent.py
"""

import asyncio

from llama_index.core.agent.workflow import FunctionAgent
from llama_index.llms.openai import OpenAI

from llama_index.tools.tenki import TenkiToolSpec


async def main() -> None:
    tenki_spec = TenkiToolSpec()
    agent = FunctionAgent(
        tools=tenki_spec.to_tool_list(),
        llm=OpenAI(model="gpt-4.1"),
    )
    try:
        resp = await agent.run(
            "Write and run Python that computes the 10th Fibonacci number, "
            "then tell me the result."
        )
        print(resp)
    finally:
        tenki_spec.close()


if __name__ == "__main__":
    asyncio.run(main())
