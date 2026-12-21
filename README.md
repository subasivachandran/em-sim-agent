# EM simulation setup agent

A patch antenna can have a deep S11 minimum and still miss its target frequency. This Python workflow checks both values. It validates a request such as **“2.4 GHz patch antenna on FR4”** with Pydantic, estimates the patch dimensions and uses scikit-rf to analyse a separate synthetic circuit.

**Example result** — The sweep reaches −20.83 dB at 2.448 GHz. At the requested 2.4 GHz, S11 is −7.84 dB, so the example misses the −10 dB threshold. The circuit has a deliberate 2% offset. It does not predict the response of the estimated antenna geometry.

LangGraph coordinates setup, execution and reporting. The default path runs offline. Optional Ollama tool calling adds a model proposal that must agree with the parsed input.

![Recorded example with a synthetic sweep](demo.gif)

## Architecture

```mermaid
flowchart TD
    A["Request"] --> B["Read units and check scope"]
    B --> C{"Local model enabled?"}
    C -->|Yes| D["Ollama proposes run_sweep"]
    D --> E["Pydantic and input cross-check"]
    C -->|No| E
    E --> F["Estimate dimensions and sweep RLC"]
    F --> G["scikit-rf S11 and target check"]
    G --> H["Report, CSV, Touchstone and plot"]
    G --> I["Optional model explanation"]
```

## Setup

Use Python 3.12. From the repository root, create a virtual environment and run the test suite. These commands use PowerShell.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m unittest -v
```

On Linux or macOS use `python3.12 -m venv .venv` and substitute `.venv/bin/python` for `.\.venv\Scripts\python.exe`. Downloads are needed for setup. The default demo needs no API key or model.

```powershell
.\.venv\Scripts\python.exe agent.py "2.4 GHz patch antenna on FR4"
.\.venv\Scripts\python.exe agent.py "2400 MHz patch on FR-4"
.\.venv\Scripts\python.exe agent.py "patch on FR4"
```

The first two should agree. The third should stop and request the missing frequency. Open `out/s11.png` and inspect `out/sweep.csv` or `out/synthetic.s1p`. Each successful run replaces the previous output in that directory.

## Understand the result

- The rectangular patch estimate uses an assumed relative permittivity of 4.4 and board thickness of 1.6 mm. It includes a fringing length correction. At 2.4 GHz it gives about 38.01 mm width and 29.42 mm length.
- The independent circuit uses R = 60 ohm, Q = 20, reference impedance 50 ohm and a resonance 2% above target. The circuit uses `Z = R [1 + j Q (f/f0 - f0/f)]`. The chosen offset explains the dip. Changing dimensions does not change this response.
- scikit-rf converts the impedance to a one-port network. The magnitude in decibels is `20 log10(|S11|)`. Reflected power in percent equals `100 × |S11|²` for the real reference impedance used here.
- At 2.4 GHz the model gives −7.84 dB, about 16.43% reflected power. It misses the illustrative ≤ −10 dB requirement at the requested frequency even though the minimum is −20.83 dB at 2.448 GHz. Accepted power can also be dissipated. S11 alone cannot establish radiation efficiency.

## Add model tool calling

For optional model mode, install [Ollama](https://docs.ollama.com/windows) and start it. Run `ollama pull qwen3:4b` once if your system has sufficient disk space and memory. The client calls the local loopback endpoint. It never falls back to a hosted API. Use only public or synthetic inputs. To select a different local model that supports the same features, set `$env:OLLAMA_MODEL` to its name in PowerShell. The automated model tests use mocked responses. Running a live model is a separate integration check.

```powershell
.\.venv\Scripts\python.exe agent.py "Check a patch on FR4 at 2400 MHz" --llm
```

Read `agent.py` in order. LangGraph carries the request, typed setup, messages and result through three nodes. The first call supplies the tool schema. A model may request one tool call. Python validates the arguments and checks the units against the request. The second call receives the computed result. The deterministic report remains visible for comparison. An invalid proposal stops execution. This is a fixed workflow with a bounded tool call.

## Further experiments

1. Reproduce the 50-ohm S11 check in `simulation.py` for a single impedance. A purely real 60-ohm load gives |S11| = 10/110.
2. Run the existing test that changes `offset_pct` from 2 to 0. Explain why the target now passes.
3. Add a separate, validated substrate configuration before supporting new materials.
4. For a full-wave extension, run the unmodified [openEMS patch example](https://docs.openems.de/en/latest/python/openEMS/Tutorials/Simple_Patch_Antenna.html) in a dedicated directory. Reproduce its port calculation first. Its substrate permittivity is 3.38. Document the geometry, material, feed, boundaries, stopping criteria and mesh refinement before changing to a documented FR4 stack-up. Keep solver and synthetic results labelled separately.

## Limitations

Only a single explicit 0.5–6 GHz patch target on FR4 is supported. The parser is intentionally narrow. Extra prose is not a reliable way to override assumptions. This example does not run openEMS or solve electromagnetic fields. A validated schema cannot make material assumptions or model commentary physically correct. No design, manufacturing or safety decision should use this demonstration.

## References

- [Patch sizing equations](https://pmc.ncbi.nlm.nih.gov/articles/PMC11769251/) and [scikit-rf Networks](https://scikit-rf.readthedocs.io/en/latest/tutorials/Networks.html)
- [LangGraph](https://github.com/langchain-ai/langgraph), [Pydantic models](https://docs.pydantic.dev/latest/concepts/models/) and [Ollama tool calling](https://docs.ollama.com/capabilities/tool-calling)
