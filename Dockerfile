# The chat demo, built for Cloud Run by app/deploy.sh.
FROM python:3.13-slim

COPY --from=ghcr.io/astral-sh/uv:0.13.5 /uv /bin/uv
WORKDIR /srv
ENV UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy PYTHONUNBUFFERED=1 PATH="/srv/.venv/bin:$PATH"

# Dependencies first, so a code change doesn't reinstall them. The demo group, without the dev tools.
COPY pyproject.toml uv.lock ./
RUN uv sync --frozen --no-default-groups --group demo

# The code, and the three things the demo needs from data/ (which isn't in git): article titles and links, the
# articles themselves, and the article embeddings it searches.
COPY app/ app/
COPY eval/*.py eval/
COPY eval/search_configs/ eval/search_configs/
COPY data/metadata.jsonl data/
COPY data/html/ data/html/
COPY data/embeddings/gemini-embedding-2-768-350w.jsonl data/embeddings/

# Split the articles into their search pieces now, so starting up reads one file instead of parsing 6,221 articles,
# which took 50 s on Cloud Run.
RUN python app/build_pieces.py

USER nobody
CMD ["app/start.sh"]
