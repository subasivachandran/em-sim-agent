"""Trace the graph nodes in order. The model cannot select a program or a file path."""

import argparse
import json
import re
from typing import TypedDict

from langgraph.graph import END, START, StateGraph
from simulation import Setup, explain, simulate

from local_model import chat

TOOL = {
    "type": "function",
    "function": {
        "name": "run_sweep",
        "description": "Run a synthetic patch response example from one explicit target frequency.",
        "parameters": Setup.model_json_schema(),
    },
}


class State(TypedDict, total=False):
    request: str
    llm: bool
    out: str
    setup: Setup
    messages: list
    result: dict
    summary: str
    commentary: str


def read_request(text):
    """Independent guard. Accept a deliberately narrow single-frequency grammar."""
    values = re.findall(r"(?<![\w.,+\-])(\d+(?:\.\d+)?)\s*(GHz|MHz)\b", text, re.IGNORECASE)
    rest = re.sub(r"\bfr[- ]?4\b", "", text, flags=re.IGNORECASE)
    if (
        len(values) != 1
        or not re.search(r"\bpatch\b", text, re.IGNORECASE)
        or not re.search(r"\bfr[- ]?4\b", text, re.IGNORECASE)
        or len(re.findall(r"\d+(?:[.,]\d+)?", rest)) != 1
        or re.search(r"\b(dipole|rogers|ptfe|except|not|instead|without)\b", text, re.IGNORECASE)
    ):
        raise ValueError(
            "Provide one frequency and units, patch and FR4. Example: 2.4 GHz patch on FR4"
        )
    number, unit = values[0]
    ghz = float(number) / (1000 if unit.lower() == "mhz" else 1)
    return Setup(frequency_ghz=ghz, antenna="patch", substrate="FR4")


def plan(state):
    expected = read_request(state["request"])
    if not state["llm"]:
        return {"setup": expected}
    messages = [
        {
            "role": "system",
            "content": "Call run_sweep once. Convert MHz to GHz. Never guess missing inputs.",
        },
        {"role": "user", "content": state["request"]},
    ]
    proposal = chat(messages, [TOOL])
    calls = proposal.get("tool_calls") or []
    if len(calls) != 1 or calls[0]["function"]["name"] != "run_sweep":
        raise ValueError("Expected one run_sweep tool call. No sweep ran.")
    setup = Setup.model_validate(calls[0]["function"]["arguments"])
    if setup != expected:
        raise ValueError("Model parameters disagree with the explicit request. No sweep ran.")
    return {"setup": setup, "messages": messages + [proposal]}


def execute(state):
    return {"result": simulate(state["setup"], state.get("out"))}


def report(state):
    result = state["result"]
    answer = {"summary": explain(result)}
    if state["llm"]:
        followup = [
            {"role": "tool", "tool_name": "run_sweep", "content": json.dumps(result)},
            {
                "role": "user",
                "content": "Explain in two sentences why the minimum alone can mislead. "
                "Use only these results. Mention the synthetic model. Do not infer radiation efficiency.",
            },
        ]
        answer["commentary"] = chat(state["messages"] + followup)["content"]
    return answer


graph = StateGraph(State)
for node in (plan, execute, report):
    graph.add_node(node.__name__, node)
graph.add_edge(START, "plan")
graph.add_edge("plan", "execute")
graph.add_edge("execute", "report")
graph.add_edge("report", END)
app = graph.compile()

if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("request", nargs="?", default="2.4 GHz patch antenna on FR4")
    cli.add_argument("--llm", action="store_true")
    args = cli.parse_args()
    print("Ollama + guarded tools" if args.llm else "Offline parser + LangGraph | Synthetic RLC")
    try:
        state = app.invoke({"request": args.request, "llm": args.llm, "out": "out"})
    except (ValueError, RuntimeError, KeyError, TypeError) as e:
        cli.error(str(e))
    print(state["setup"].model_dump_json())
    v = state["result"]
    print(f"First estimate: W = {v['width_mm_estimate']} mm, L = {v['length_mm_estimate']} mm")
    print(state["summary"])
    print("Files: out/s11.png, out/sweep.csv, out/synthetic.s1p")
    if args.llm:
        print("Model commentary (review):", state["commentary"])
