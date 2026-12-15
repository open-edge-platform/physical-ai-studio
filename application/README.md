<p align="center">
  <img src="../docs/assets/physical_ai_studio.png" alt="Physical AI Studio Application" width="100%">
</p>

# Physical AI Studio Application

Studio application for collecting demonstration data, managing datasets, training VLA model policies, and running trained policies on robot environments.

The application provides a graphical interface to:

- Set up robot arms and cameras.
- Create reusable robot-camera environments.
- Record and review demonstration datasets.
- Train policies using the PhysicalAI library.
- Run trained policies in Studio or deploy them with [OpenVINO PhysicalAI](https://github.com/openvinotoolkit/physicalai).

<!-- markdownlint-disable MD033 -->
<p align="center">
  <img src="../docs/assets/application.gif" alt="Application demo" width="100%">
</p>
<!-- markdownlint-enable MD033 -->

## Start Here

Documentation follows the [Diátaxis framework](https://diataxis.fr/). Start at the [documentation home](./docs/index.md).

| Task                        | Documentation                                                       |
| --------------------------- | ------------------------------------------------------------------- |
| Install the application     | [Installation](./docs/getting-started/installation.md)              |
| Update an existing setup    | [Updating Studio](./docs/how-to/updating.md)                        |
| Complete the first workflow | [Quickstart](./docs/getting-started/quickstart.md)                  |

## Application Guides

| Guide                                                                     | Description                                                                       |
| ------------------------------------------------------------------------- | --------------------------------------------------------------------------------- |
| [Installation](./docs/getting-started/installation.md)                    | Install with Docker or run backend and UI natively.                               |
| [Quickstart](./docs/getting-started/quickstart.md)                        | Create a project, set up hardware, record data, train a model, and run inference. |
| [Studio workflow](./docs/getting-started/studio-workflow.md)              | Record, train, and deploy end to end.                                             |
| [Updating Studio](./docs/how-to/updating.md)                              | Refresh Docker images, dependencies, and services after pulling changes.          |
| [Environments](./docs/how-to/environments.md)                             | Configure robots, cameras, and environments.                                      |
| [Virtual USB Ports](./docs/how-to/virtual-usb-ports.md) (optional)        | Connect to robot serial devices over TCP using `socat` virtual ports.             |
| [Datasets](./docs/how-to/datasets.md)                                     | Record, review, import, and export demonstration datasets.                        |
| [Training](./docs/how-to/training.md)                                     | Train model policies from recorded datasets.                                      |
| [Remote Training](./docs/how-to/remote-training/README.md) (optional)            | Configure and use trainers on self-managed infrastructure or AWS.                 |
| [Deployment](./docs/how-to/deployment.md)                                 | Run trained policies in Studio or deploy them externally.                         |

## Components

| Component                 | Description                                                    | Documentation                         |
|---------------------------|----------------------------------------------------------------|---------------------------------------|
| **[Backend](./backend/)** | FastAPI server for data management and training orchestration. | [Backend README](./backend/README.md) |
| **[UI](./ui/)**           | React web application.                                         | [UI README](./ui/README.md)           |
| **[Docker](./docker/)**   | Containerized application runtime.                             | [Docker README](./docker/README.md)   |

## See Also

- [Main Repository](../README.md) - Project overview and library quick start.
- [Library](../library/README.md) - Python SDK for programmatic usage.
