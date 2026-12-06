# Track 1 agent, version 08 (variant 6_8, built from 07 through variants 6_4 to 6_8): 07 plus richer input previews,
# whole read results, writes kept when they fit, real input paths, checks for placeholder and constant columns,
# generator and snapshot consistency, resampling ties, stated count ranges and arch scaling, and the Final's limits
# (25 requests per unit, the card's timeout_sec capped at 1,200 s).
#   docker build --platform linux/amd64 -t yinloonkhor/t1-smol:v08 agent_smol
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
