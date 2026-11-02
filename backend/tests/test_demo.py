def test_demo_samples(client):
    resp = client.get("/api/demo/samples")
    assert resp.status_code == 200
    data = resp.json()
    assert isinstance(data, list)
    assert len(data) >= 6
    sample = data[0]
    assert "id" in sample
    assert "title" in sample
    assert "expected_subject_code" in sample
    assert sample["expected_subject_code"] == "s-001"

