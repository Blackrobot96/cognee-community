"""Offline cognee-1.6.1 conformance tests. No database, no secrets."""

from cognee_community_graph_adapter_age import AgeAdapter, register
from contract_suite import assert_graph_contract
from contract_suite.graph_contract import assert_registered


def test_conforms_to_cognee_graph_contract():
    assert_graph_contract(AgeAdapter)


def test_register_adds_age_provider():
    register()
    assert_registered("age", AgeAdapter)
