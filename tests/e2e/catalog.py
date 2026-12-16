"""Synthetic catalog for the service smoke test."""

from api.config import ELASTICSEARCH_ITEMS_INDEX
from api.core.elasticsearch_client import create_elasticsearch_client
from api.db.models import Item, ItemEmbedding
from api.db.session import get_sessionmaker
from etl.elasticsearch_index import ensure_items_index
from etl.elasticsearch_sync import sync_catalog


def seed_catalog() -> None:
    if ELASTICSEARCH_ITEMS_INDEX != "seenemall_e2e_items":
        raise RuntimeError("Refusing to seed an index outside the E2E stack")
    session_factory = get_sessionmaker()
    with session_factory.begin() as session:
        if session.get_bind().engine.url.database != "seenemall_e2e":
            raise RuntimeError("Refusing to seed a database outside the E2E stack")
        for offset, title, overview in (
            (0, "The Europa Signal", "A space station crew investigates a mystery."),
            (1, "A Garden in Spring", "Neighbors restore a community garden."),
        ):
            item = Item(
                # TMDB allocates movie and TV identifiers separately.
                tmdb_id=900001,
                media_type="movie" if offset == 0 else "tv",
                title=title,
                overview=overview,
                runtime=95,
                release_year=2025,
                original_language="en",
                genres=(
                    [
                        {"id": 878, "name": "Science Fiction"},
                        {"id": 9648, "name": "Mystery"},
                    ]
                    if offset == 0
                    else []
                ),
            )
            session.add(item)
            session.flush()
            vector = [0.0] * 384
            vector[offset] = 1.0
            session.add(ItemEmbedding(item_id=item.id, version="v1", vector=vector))
    with create_elasticsearch_client() as client:
        ensure_items_index(client)
    if sync_catalog(refresh=True)["indexed"] != 2:
        raise RuntimeError("Expected two catalog items in Elasticsearch")


if __name__ == "__main__":
    seed_catalog()
