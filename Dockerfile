FROM python:3.12-slim

WORKDIR /app
COPY pyproject.toml LICENSE README.md ./
COPY specdecode_bench/ ./specdecode_bench/
COPY tests/ ./tests/

CMD ["python3", "-m", "unittest", "discover", "-s", "tests", "-v"]
