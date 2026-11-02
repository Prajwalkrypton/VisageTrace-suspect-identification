import numpy as np
from app.services.media_service import media_service


def test_media_save_and_fetch(client):
    test_img = np.zeros((100, 100, 3), dtype=np.uint8)
    url = media_service.save_stage("test-query-id", "sketch_input", test_img)
    assert url == "/media/queries/test-query-id/sketch_input.png"

    resp = client.get(url)
    assert resp.status_code == 200
    assert resp.headers["content-type"] == "image/png"


def test_media_path_traversal(client):
    # Traversal should not be allowed or return 404
    resp = client.get("/media/queries/../../etc/passwd")
    assert resp.status_code in (404, 400)

