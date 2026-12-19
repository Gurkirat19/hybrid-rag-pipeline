"""Frontend build serving: dist index + hashed assets + tightened CSP."""
import os

import pytest
from fastapi.testclient import TestClient

from app.main import FRONTEND, app

client = TestClient(app)


@pytest.mark.skipif(not FRONTEND.exists(),
                    reason="frontend not built (cd frontend && npm run build)")
def test_dist_index_and_assets_served_with_csp():
    r = client.get("/")
    assert r.status_code == 200
    assert 'id="root"' in r.text
    csp = r.headers["content-security-policy"]
    assert "script-src 'self'" in csp
    assert "script-src 'self' 'unsafe-inline'" not in csp
    assert r.headers["x-content-type-options"] == "nosniff"
    # every asset referenced by the built index must resolve same-origin
    import re
    assets = ['/' + a.lstrip('./') for a in
              re.findall(r'(?:src|href)="(\.?/assets/[^"]+)"', r.text)]
    assert assets, "built index references no /assets files"
    for asset in assets:
        assert client.get(asset).status_code == 200
