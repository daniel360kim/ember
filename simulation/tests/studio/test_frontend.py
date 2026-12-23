import pytest
from starlette.applications import Starlette
from starlette.testclient import TestClient

from ember_sim.studio.frontend import add_front_end

NAVIGATION = {"accept": "text/html,application/xhtml+xml,*/*;q=0.8"}


@pytest.fixture
def build(tmp_path):
    (tmp_path / "static" / "assets").mkdir(parents=True)
    (tmp_path / "static" / "index.html").write_text("<title>studio</title>")
    (tmp_path / "static" / "assets" / "app-1a2b.js").write_text("run()")
    (tmp_path / "secret.txt").write_text("secret")
    return tmp_path / "static"


def site(directory):
    app = Starlette()
    add_front_end(app, directory)
    return TestClient(app)


def test_pages_and_files(build):
    client = site(build)
    page = client.get("/")
    assert page.text == "<title>studio</title>" and page.headers["cache-control"] == "no-cache"
    assert "frame-ancestors 'self'" in page.headers["content-security-policy"]
    script = client.get("/assets/app-1a2b.js")
    assert script.text == "run()" and "immutable" in script.headers["cache-control"] and "javascript" in script.headers["content-type"]
    assert client.get("/", headers={"if-none-match": page.headers["etag"]}).status_code == 304


def test_client_side_routes_get_the_application(build):
    client = site(build)
    for path in ("/runs/20261223-101500-hop-1a2b", "/vehicles/my.rocket", "/assets"):
        assert client.get(path, headers=NAVIGATION).text == "<title>studio</title>"
    assert client.get("/assets/old-9f9f.js").status_code == 404  # a script gets no page
    assert client.get("/api/nothing", headers=NAVIGATION).status_code == 404
    assert client.post("/runs").status_code == 405


@pytest.mark.parametrize("path", ["/%2e%2e/secret.txt", "/assets/%2e%2e/%2e%2e/secret.txt", "//etc/passwd", "/%2fetc%2fpasswd"])
def test_nothing_outside_the_build_is_served(build, path):
    assert site(build).get(path).status_code == 404


def test_a_missing_build_is_explained(tmp_path):
    r = site(tmp_path / "static").get("/", headers=NAVIGATION)
    assert r.status_code == 503 and "npm run build" in r.text
