# Track 1 agent, version 04 (variant 3_11: native tool calling, a python notebook, output checks, enforced write sizes,
# tolerant arguments and a hard watchdog). Build from this folder:
#   docker build --platform linux/amd64 -t yinloonkhor/t1-smol:v04 agent_smol
# The loop uses the openai client; smolagents' LocalPythonExecutor backs the python notebook tool.
# Only the agent's own files go into the image (no tests, no dev tools, no other agent).
FROM finance-bench-sandbox:latest
RUN pip install --no-cache-dir "smolagents[openai]==1.26.0"
COPY solve.py support.py tools.py retrieve.py /agent/
COPY skills /agent/skills
COPY helpers /agent/helpers
ENV HOME=/tmp HF_HOME=/tmp/hf PYTHONDONTWRITEBYTECODE=1
LABEL qfbench2.interface_version="2.0"
ENTRYPOINT ["python", "/agent/solve.py"]
