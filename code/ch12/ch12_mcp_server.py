"""A tiny Model Context Protocol (MCP) server for the course assistant (Chapter 12, Sec. 12.5).

What:     exposes the chapter's calculator and handbook search as MCP tools, and every
          handbook file as an MCP resource, so that any MCP host (a chat app, an IDE, a
          coding agent) can use them without our agent loop. The tool's JSON schema is
          generated from the Python type hints and the docstring.
Book:     the MCP paragraph and listing of Sec. 12.5.
Run:      python ch12_mcp_server.py           (stdio server)
          python ch12_mcp_server.py --selftest
          (lists the tools and calls each once in-process, no host needed)
Needs:    the official Python SDK, mcp 2.x (`pip install "mcp>=2,<3"`). In SDK 1.x the
          class was called FastMCP (`from mcp.server.fastmcp import FastMCP`).
Runtime:  the self-test takes a few seconds (BM25 only; no model download).
"""
import asyncio
import sys

from mcp.server import MCPServer

from ch12_common import DATA, BM25, chunk_sections, load_sections, rank, safe_eval

CHUNKS = chunk_sections(load_sections())
INDEX = BM25([c.text for c in CHUNKS])
server = MCPServer("course-assistant")


@server.tool()
def search_handbook(query: str) -> str:
    """Search the course handbook. Returns the 3 most relevant passages with their ids."""
    top = rank(INDEX.scores(query))[:3]
    return "\n".join(f"[{CHUNKS[i].id}] {CHUNKS[i].text}" for i in top)


@server.tool()
def calculator(expression: str) -> float:
    """Evaluate an arithmetic expression with numbers, + - * / ^ and brackets."""
    return round(safe_eval(expression), 4)          # never eval(): see ch12_common.safe_eval


@server.resource("handbook://{name}")
def handbook_file(name: str) -> str:
    """One handbook document, e.g. handbook://grading."""
    path = DATA / f"{name}.md"
    if path.parent != DATA or not path.exists():    # no "../" escapes from the folder
        raise ValueError(f"no handbook document called {name!r}")
    return path.read_text()


async def selftest():
    for t in await server.list_tools():
        print(t.name, "->", t.input_schema)
    r = await server.call_tool("calculator", {"expression": "(70 - 48.6) / 0.35"})
    print("calculator:", r.content[0].text)
    r = await server.call_tool("search_handbook", {"query": "Form LS-1"})
    print("search:", r.content[0].text[:80], "...")


if __name__ == "__main__":
    if "--selftest" in sys.argv:
        asyncio.run(selftest())
    else:
        server.run()                                 # stdio: the host starts us as a subprocess
