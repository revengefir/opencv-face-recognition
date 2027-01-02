FROM astral/uv:python3.15-alpine
WORKDIR /api
COPY . .
RUN mkdir -p db
RUN uv sync
RUN uv pip install "fastapi[standard]"
CMD ["uv", "run", "fastapi", "run"]


