"""Step 1.5: create an Agent Search data store and import the articles into it.

The layout parser is billed per page on every import, so this only prints a cost
estimate unless --run is given, and it never imports into an existing store.

    uv run python ingest/create_store.py wix-kb-pilot --chunk-size 500 --limit 100 --run
"""

import argparse
import json
import math

from build_kb import DATA, DEFAULT_BUCKET
from google.api_core.exceptions import AlreadyExists
from google.cloud import discoveryengine_v1 as de
from google.cloud import storage

PROJECT = "support-rag-eval"
COLLECTION = f"projects/{PROJECT}/locations/global/collections/default_collection"
USD_PER_PAGE = 10 / 1000
CHARS_PER_PAGE = 3000


def data_store(store_id, chunk_size):
    """Chunking and parser settings can't be changed after the store is created."""
    processing = de.DocumentProcessingConfig
    return de.DataStore(
        display_name=store_id,
        industry_vertical=de.IndustryVertical.GENERIC,
        solution_types=[de.SolutionType.SOLUTION_TYPE_SEARCH],
        content_config=de.DataStore.ContentConfig.CONTENT_REQUIRED,
        document_processing_config=processing(
            chunking_config=processing.ChunkingConfig(
                layout_based_chunking_config=processing.ChunkingConfig.LayoutBasedChunkingConfig(
                    chunk_size=chunk_size, include_ancestor_headings=True
                )
            ),
            default_parsing_config=processing.ParsingConfig(
                layout_parsing_config=processing.ParsingConfig.LayoutParsingConfig()
            ),
        ),
    )


def max_pages(documents):
    """Upper bound on billed pages: counts HTML tags as characters."""
    sizes = [len((DATA / "html" / f"{d['id']}.html").read_text(encoding="utf-8")) for d in documents]
    return sum(math.ceil(size / CHARS_PER_PAGE) for size in sizes)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("store_id")
    parser.add_argument("--chunk-size", type=int, required=True, help="tokens per chunk, 100-500")
    parser.add_argument("--limit", type=int, help="import only the first N articles")
    parser.add_argument("--ids", nargs="+", help="import only these article IDs")
    parser.add_argument("--bucket", default=DEFAULT_BUCKET)
    parser.add_argument("--run", action="store_true", help="create the store and import (costs money)")
    args = parser.parse_args()

    with open(DATA / "metadata.jsonl", encoding="utf-8") as f:
        lines = f.read().splitlines()[: args.limit]
    if args.ids:
        lines = [line for line in lines if json.loads(line)["id"] in args.ids]
        if len(lines) != len(args.ids):
            raise SystemExit(f"only found {len(lines)} of {len(args.ids)} article IDs")
    pages = max_pages([json.loads(line) for line in lines])
    print(f"{args.store_id}: {len(lines)} articles, at most {pages} pages, ${pages * USD_PER_PAGE:.2f}")
    if not args.run:
        print("Estimate only. Add --run to create the store and import.")
        return

    try:
        de.DataStoreServiceClient().create_data_store(
            parent=COLLECTION, data_store=data_store(args.store_id, args.chunk_size), data_store_id=args.store_id
        ).result(timeout=600)
    except AlreadyExists:
        raise SystemExit(f"{args.store_id} already exists. Not importing again.") from None
    print("store created")

    metadata_path = f"imports/{args.store_id}.jsonl"
    bucket = storage.Client(project=PROJECT).bucket(args.bucket)
    bucket.blob(metadata_path).upload_from_string("\n".join(lines) + "\n", content_type="application/json")

    operation = de.DocumentServiceClient().import_documents(
        de.ImportDocumentsRequest(
            parent=f"{COLLECTION}/dataStores/{args.store_id}/branches/default_branch",
            gcs_source=de.GcsSource(input_uris=[f"gs://{args.bucket}/{metadata_path}"], data_schema="document"),
            reconciliation_mode=de.ImportDocumentsRequest.ReconciliationMode.INCREMENTAL,
        )
    )
    print(f"import started: {operation.operation.name}")


if __name__ == "__main__":
    main()
