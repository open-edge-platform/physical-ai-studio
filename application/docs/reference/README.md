---
sidebar_position: 6
sidebar_label: Reference
---

# Reference

Studio reference describes application operations and integration boundaries, not an independently maintained copy of the Runtime or Training API.

- [Commands](commands.md) identifies the Studio backend, CLI, Docker, and remote trainer entry points.
- [Training backends](training-backends/README.md) compares local, self-hosted, and cloud workflows, including dataset transfer, cancellation, and resource ownership.
- [Robot plugins](robot-plugins.md) documents the robot catalog contract, UI schema item kinds, and curated robot plugins.
- [Camera plugins](camera-plugins.md) documents the camera catalog contract, `CameraProbe`, UI schema item kinds, and curated camera plugins.
- [Model policies](policies.md) documents how Studio's policy catalog exposes `physicalai-train` policies in the UI and links to the library policy guides.

The Studio backend's FastAPI/OpenAPI schema from the installed version is authoritative for client integration. These repository files own implementation detail:

- [Backend guide](https://github.com/open-edge-platform/physical-ai-studio/blob/main/application/backend/README.md)
- [Remote trainer contract](https://github.com/open-edge-platform/physical-ai-studio/blob/main/application/backend/docs/remote-trainer.md)
- [Plugin registration guide](../development/robot-plugins.md)
- [Model export notes](https://github.com/open-edge-platform/physical-ai-studio/blob/main/docs/development/model-exports.md)

For library contracts, use the [PhysicalAI library](https://github.com/open-edge-platform/physical-ai-studio/blob/main/library/README.md) or [OpenVINO PhysicalAI](https://github.com/openvinotoolkit/physicalai). Provider orchestration does not establish arbitrary training-engine replacement.
