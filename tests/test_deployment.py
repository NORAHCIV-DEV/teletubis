"""Comprobaciones del nuevo contrato de disponibilidad."""
from types import SimpleNamespace
from deployment import health
import json


def request(bundle=None, segmenter=None):
    return SimpleNamespace(app=SimpleNamespace(state=SimpleNamespace(
        bundle=bundle, segmenter=segmenter)))


def test_health_requires_bundle():
    assert health(request()).status_code == 503


def test_health_checks_segmentation_provenance():
    manifest = {"scenario": "B", "dataset_logical_sha256": "abc", "artifact_set_id": "bundle"}
    bundle = {"manifest": manifest}
    correct = SimpleNamespace(metadata={"scenario": "B", "dataset_logical_sha256": "abc"})
    wrong = SimpleNamespace(metadata={"scenario": "A", "dataset_logical_sha256": "xyz"})
    assert health(request(bundle, wrong)).status_code == 503
    response = health(request(bundle, correct))
    assert response.status_code == 200
    assert json.loads(response.body)["artifact_set_id"] == "bundle"
