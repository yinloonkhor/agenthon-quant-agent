# Track 1 agent, version 09 (variant 7_25, built from 08 = 7_5 through variants 7_6 to 7_25): 08 plus text mode after
# cut replies (code sent as plain text is kept, run as it arrives and capped at 4 parts), a repeated-error breaker,
# a save-early note, deeper reasoning after a repeated error or a held final_answer, no core dumps at script timeouts,
# wider re-reads, exact-spec output checks (keys, columns, ranks, numbers saved as text), an overlap join for text
# parts, error context lines and indentation repair for edits, restored script lints, and convention notes
# (many as exact code) from six rounds of pass-vs-fail analysis of failing units; lexicon and IPCA helper defaults.
#   docker build --platform linux/amd64 -t yinloonkhor/t1-smol:v09 agent_smol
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
