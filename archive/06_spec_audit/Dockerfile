# Track 1 agent, version 06 (variant 5_12, built from 05 through variants 5_1 to 5_12): 05's loop (native tool
# calling with the model's trained tool names, a python notebook and a script runner that keeps variables between
# runs, BM25 retrieval of skills and helper groups) plus a spec audit of the saved files and lints of the agent's own
# scripts that hold the final answer once on a clear mismatch, notes the model wrote from its own past mistakes, more
# tested helpers (Hull-White, SVI, compound-Poisson FFT, finite-difference American options) and a 38k load budget.
#   docker build --platform linux/amd64 -t yinloonkhor/t1-smol:v06 agent_smol
# The loop uses the openai client; smolagents' LocalPythonExecutor backs the python notebook tool.
# Only the agent's own files go into the image (no tests, no dev tools, no other agent).
FROM finance-bench-sandbox:latest
RUN pip install --no-cache-dir "smolagents[openai]==1.26.0"
COPY solve.py support.py tools.py retrieve.py t1_runner.py /agent/
COPY skills /agent/skills
COPY helpers /agent/helpers
ENV HOME=/tmp HF_HOME=/tmp/hf PYTHONDONTWRITEBYTECODE=1
LABEL qfbench2.interface_version="2.0"
ENTRYPOINT ["python", "/agent/solve.py"]
