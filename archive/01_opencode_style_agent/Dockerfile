FROM finance-bench-sandbox:latest

COPY agent.py /agent/agent.py
COPY skills /agent/skills
LABEL qfbench2.interface_version="2.0"

# The harness passes `solve --task-dir ... --out ...`; the verb arrives as the first argument.
ENTRYPOINT ["python", "/agent/agent.py"]
