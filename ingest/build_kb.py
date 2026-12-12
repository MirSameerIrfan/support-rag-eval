"""Steps 1.2 and 1.3: write one HTML file per article, plus the import metadata.

Outputs data/html/<id>.html and data/metadata.jsonl. Each metadata line becomes one
Agent Search document whose ID is the WixQA article ID, so citations can be scored
by comparing IDs.
"""

import argparse
import json
import shutil
from html import escape
from pathlib import Path

from clean_html import clean_html

DATA = Path(__file__).parents[1] / "data"
DEFAULT_BUCKET = "support-rag-eval-kb"


def to_html(article):
    """Wrap the article body in a full page. The source HTML has no title or h1."""
    title = escape(article["title"])
    return (
        f'<!DOCTYPE html>\n<html lang="en">\n<head><meta charset="utf-8"><title>{title}</title></head>\n'
        f"<body>\n<h1>{title}</h1>\n{clean_html(article['html_content'])}\n</body>\n</html>\n"
    )


def to_metadata(article, bucket):
    """One line of the import file, in the Discovery Engine `document` schema."""
    return {
        "id": article["id"],
        "structData": {
            "title": article["title"],
            "url": article["url"],
            "article_type": article["article_type"],
        },
        "content": {
            "mimeType": "text/html",
            "uri": f"gs://{bucket}/html/{article['id']}.html",
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bucket", default=DEFAULT_BUCKET, help="Cloud Storage bucket the files will live in")
    bucket = parser.parse_args().bucket

    with open(DATA / "wixqa" / "wix_kb_corpus.jsonl", encoding="utf-8") as f:
        articles = [json.loads(line) for line in f]

    html_dir = DATA / "html"
    shutil.rmtree(html_dir, ignore_errors=True)  # generated files only, so no stale articles remain
    html_dir.mkdir()
    with open(DATA / "metadata.jsonl", "w", encoding="utf-8") as metadata:
        for article in articles:
            (html_dir / f"{article['id']}.html").write_text(to_html(article), encoding="utf-8")
            metadata.write(json.dumps(to_metadata(article, bucket), ensure_ascii=False) + "\n")
    print(f"{len(articles)} articles written for gs://{bucket}")


if __name__ == "__main__":
    main()
