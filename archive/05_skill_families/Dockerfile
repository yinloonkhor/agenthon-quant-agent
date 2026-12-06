# Track 1 agent, version 05 (variant 4_16, built from 04 through variants 4_1 to 4_16): native tool calling with the
# model's trained tool names, a python notebook and a script runner that keeps variables between runs (t1_runner.py),
# retries on rate limits, BM25 retrieval of 13 skills (family skills plus specialists) and of the helper groups each
# skill relies on, numerically verified skills and helpers, output checks, enforced write sizes and a hard watchdog.
#   docker build --platform linux/amd64 -t yinloonkhor/t1-smol:v05 agent_smol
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
