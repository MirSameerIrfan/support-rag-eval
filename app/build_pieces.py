"""Write the article pieces the demo searches to data/pieces-<words>w.json, so it starts without parsing every article.

    uv run python app/build_pieces.py

The Dockerfile runs it, so the pieces in the image always match its articles. Splitting 6,221 articles at startup took
50 s on Cloud Run, and the first visitor after a scale to zero waited for it.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parents[1] / "eval"))

from embeddings import read_config, save_pieces


def main():
    words = read_config(read_config("best")["embeddings_from"])["piece_words"]
    path, count = save_pieces(words)
    print(f"{count:,} pieces written to {path}")


if __name__ == "__main__":
    main()
