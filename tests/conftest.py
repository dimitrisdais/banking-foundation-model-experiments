"""Skip what cannot run: tests marked `data` without the prepared dataset, tests that need the published weights without them."""

import pytest

from egmbd import paths

NEEDS_WEIGHTS = ("test_boundary_events", "test_history_ignores_future_events")


def pytest_collection_modifyitems(items):
    no_data = not (paths.ROWS / "val_labels.parquet").exists()
    no_weights = not (paths.HUB / "trx-oot-s42/model.safetensors").exists()
    for i in items:
        if no_data and i.get_closest_marker("data"):
            i.add_marker(pytest.mark.skip(reason="run scripts/download.py and scripts/reproduce.py prepare first"))
        elif no_weights and i.originalname in NEEDS_WEIGHTS:
            i.add_marker(pytest.mark.skip(reason="run scripts/download.py --weights first"))
