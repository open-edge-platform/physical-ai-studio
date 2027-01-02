---
sidebar_position: 7
sidebar_label: Development
---

# Development

Contributor documentation for Studio itself: setting up a development environment, extending the robot catalog, and following repository standards.

| Guide                                                   | Description                                                                       |
| ------------------------------------------------------- | --------------------------------------------------------------------------------- |
| [Contributing](contributing.md)                         | Development setup, local Runtime and plugin testing, hooks, and pull requests      |
| [Robot plugins](robot-plugins.md)                       | Install, use, and develop robot plugins that extend Studio's robot catalog         |
| [Camera plugins](camera-plugins.md)                     | Install, use, and develop camera plugins that extend Studio's camera catalog       |
| [Testing and standards](testing-and-standards.md)       | Coding standards, end-to-end simulation testing, and model export structure        |

## Where Studio fits

Studio is the application layer of a larger repository and stack:

| Component                    | Location               | Description                                              |
| ---------------------------- | ---------------------- | -------------------------------------------------------- |
| Library (VLA framework)      | `library/`             | Core vision-language-action policy framework              |
| Backend (FastAPI server)     | `application/backend/` | API server built on top of the library                    |
| Frontend (React UI)          | `application/ui/`      | Web interface for interacting with the backend            |
| Studio documentation         | `application/docs/`    | This documentation set                                    |

The library is standalone, while the application (backend and frontend) provides a GUI on top of it.

## Understand the internals

- [Runtime session architecture](../explanation/runtime-session-architecture.md) for how a session drives a robot.
- [Robot plugin architecture](../explanation/robot-plugin-architecture.md) for the plugin boundary and catalog contract.
- [Architecture](../explanation/architecture.md) for how Studio, Training, and Runtime fit together.

## Repository documents

- [Contributing guide](https://github.com/open-edge-platform/physical-ai-studio/blob/main/CONTRIBUTING.md)
- [Coding standards](https://github.com/open-edge-platform/physical-ai-studio/blob/main/docs/development/coding-standards.md)
- [Library security rules](https://github.com/open-edge-platform/physical-ai-studio/blob/main/library/docs/development/security.md)
- [Code of conduct](https://github.com/open-edge-platform/physical-ai-studio/blob/main/CODE_OF_CONDUCT.md)
