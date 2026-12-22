import subprocess
import sys
from pathlib import Path
from textwrap import dedent


def test_studio_starts_without_importing_ml_frameworks() -> None:
    script = dedent("""
        import sys

        from cli import cli
        from db.migration import MigrationManager
        from main import app
        from api.dependencies import get_robot_catalog_service
        from plugins.catalog_registry import get_camera_catalog_registry
        from fastapi.testclient import TestClient
        from services.health_service import HealthService

        get_robot_catalog_service()
        get_camera_catalog_registry()
        app.state.health_service = HealthService()
        client = TestClient(app)
        for path in ("/api/health", "/api/system/info", "/api/openapi.json"):
            assert client.get(path).status_code == 200

        heavy = {
            "torch", "torchvision", "torchcodec", "torchao", "triton", "lerobot",
            "diffusers", "transformers", "datasets", "lightning", "openvino", "openvino_tokenizers",
            "cv2", "pandas", "pyarrow", "boto3", "sigstore", "physicalai.export",
        }
        loaded = heavy.intersection(sys.modules)
        assert not loaded, sorted(loaded)
    """)
    backend_dir = Path(__file__).resolve().parents[2]
    result = subprocess.run(
        [sys.executable, "-B", "-c", script], cwd=backend_dir, capture_output=True, text=True, check=False
    )
    assert result.returncode == 0, result.stderr
