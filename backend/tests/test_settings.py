from app.config import Settings


def test_settings_defaults():
    s = Settings()
    assert s.model_mode in ("mock", "real")
    assert s.max_upload_mb == 10
    assert s.top_k_default == 3
    assert "http://localhost:5173" in s.cors_origins_list
    assert s.media_root.name == "media"

