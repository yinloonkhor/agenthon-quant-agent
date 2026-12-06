# Track 1 agent, version 05 (experimental, native tool calling). Build from this folder:
#   docker build -t t1-tools:dev agent_05_tools
# The loop uses only the openai client; the smolagents[openai] install is kept so the image matches t1-smol:dev.
# Only the agent's own files go into the image (no tests, no dev tools, no other agent).
FROM finance-bench-sandbox:latest
RUN pip install --no-cache-dir "smolagents[openai]==1.26.0"
COPY solve.py support.py tools.py retrieve.py /agent/
COPY skills /agent/skills
COPY helpers /agent/helpers
ENV HOME=/tmp HF_HOME=/tmp/hf PYTHONDONTWRITEBYTECODE=1
LABEL qfbench2.interface_version="2.0"
ENTRYPOINT ["python", "/agent/solve.py"]
