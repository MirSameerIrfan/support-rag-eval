"""Step 1.6: create a search app on top of a data store.

The Answer API runs against an app, so each data store gets its own, with the same ID.

    uv run python ingest/create_app.py wix-kb-500
"""

import argparse

from create_store import COLLECTION
from google.cloud import discoveryengine_v1 as de


def search_app(store_id):
    """Enterprise edition with generative answers turned on."""
    return de.Engine(
        display_name=store_id,
        solution_type=de.SolutionType.SOLUTION_TYPE_SEARCH,
        industry_vertical=de.IndustryVertical.GENERIC,
        data_store_ids=[store_id],
        search_engine_config=de.Engine.SearchEngineConfig(
            search_tier=de.SearchTier.SEARCH_TIER_ENTERPRISE,
            search_add_ons=[de.SearchAddOn.SEARCH_ADD_ON_LLM],
        ),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("store_id")
    store_id = parser.parse_args().store_id
    app = (
        de.EngineServiceClient()
        .create_engine(parent=COLLECTION, engine=search_app(store_id), engine_id=store_id)
        .result(timeout=600)
    )
    print(f"app created: {app.name}")


if __name__ == "__main__":
    main()
