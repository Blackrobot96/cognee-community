"""Registration behavior of the AGE package (offline).

Mirrors the sibling packages: an explicit ``register()`` call binds the
``age`` provider in cognee's ``supported_databases`` registry via
``use_graph_adapter``.
"""

from cognee_community_graph_adapter_age import AgeAdapter, register
from cognee.infrastructure.databases.graph.supported_databases import (
    supported_databases,
)


class TestRegister:
    def test_register_binds_age_provider(self):
        register()
        assert supported_databases["age"] is AgeAdapter

    def test_register_is_idempotent(self):
        register()
        first = supported_databases["age"]
        register()
        assert supported_databases["age"] is first

    def test_register_does_not_touch_other_providers(self):
        sentinel = object()
        supported_databases["sentinel_provider"] = sentinel
        try:
            register()
            assert supported_databases["sentinel_provider"] is sentinel
            assert supported_databases["age"] is AgeAdapter
        finally:
            supported_databases.pop("sentinel_provider", None)
