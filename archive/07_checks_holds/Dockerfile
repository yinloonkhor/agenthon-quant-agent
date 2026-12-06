# Track 1 agent, version 07 (variant 6_3, built from 06 through variants 6_1 to 6_3): 06 plus more checks of the saved
# files and of the agent's own scripts (VaR units and names, GARCH scales and start values, double sign flips, NaN
# masking, double lags, placeholder zeros, ids against the inputs, listed key names), a second final_answer hold for
# problems not held before, SEC cover-page, 13F cleaning and PCA projection helpers, and convention notes.
#   docker build --platform linux/amd64 -t yinloonkhor/t1-smol:v07 agent_smol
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
