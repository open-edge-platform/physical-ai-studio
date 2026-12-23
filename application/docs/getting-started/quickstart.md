---
sidebar_position: 2
---

# Quickstart

**Goal:** configure an environment, record demonstrations, train a model, and run a supervised trial. This is the fastest path from a fresh install to your first trained model in the UI.

By the end of this guide, you will:

- Create a project.
- Configure robots and cameras.
- Create an environment.
- Record a dataset.
- Train a model.
- Run inference with that model.

Prerequisites: [Studio installed](installation.md), supported robot and camera integrations, calibrated hardware, sufficient storage, and compute appropriate to the selected policy.

:::warning Physical motion

Recording can make a follower track its leader immediately. Clear the workspace, verify limits and calibration, and keep the hardware emergency stop accessible before opening a session.

:::

## 1. Create or open a project

| **Project list**               | **After creating a new project**                                    |
| ------------------------------ | ------------------------------------------------------------------- |
| ![Project list](../assets/03-projects-list.png) | ![Setup a robot after creating a new project](../assets/03-after-new-project.png) |


Open the app and go to Projects.

- Create a new project if none exists.
- Open the project you want to work in.

Next you will want to set up the project with robots and cameras.

## 2. Set up robots and cameras

| **SO101 Leader robot**                                     | **Trossen WidowX AI follower robot**                                 | **Robots list**                           |
| ---------------------------------------------------------- | -------------------------------------------------------------------- | ----------------------------------------- |
| ![Setup a new SO101 Leader robot](../assets/04-robots-new-so101-leader.png) | ![Setup a new WidowXAI follower robot](../assets/04-robots-new-widowxai-follower.png) | ![List of configured robots](../assets/04-robots-list.png) |


In Robots:

- Add a follower robot.
- Add a leader (teleoperator) robot.

| **New USB Camera**                                   | **Cameras list**                            |
| ---------------------------------------------------- | ------------------------------------------- |
| ![Setup a new overview camera](../assets/04-cameras-new-overview.png) | ![List of configured cameras](../assets/04-cameras-list.png) |


In Cameras:

- Add one or more cameras.
- Verify each camera preview before saving.

See [Environments](../how-to/environments.md) for calibration and connection details.

## 3. Create an environment

| **New environment**                          | **Environment list**                       |
| -------------------------------------------- | ------------------------------------------ |
| ![Setup a new environment](../assets/04-environment-new.png) | ![List of environments](../assets/04-environments-list.png) |


In Environments:

- Choose the follower and leader robot pair.
- Add cameras used for recording.
- Save the environment.

Keep camera names stable: the dataset and the trained policy depend on them.

## 4. Create a dataset and record episodes

| **Create a new**                     | **Dataset recording**                 |
| ------------------------------------ | ------------------------------------- |
| ![Create a new dataset](../assets/05-datasets-new.png) | ![Record episodes](../assets/05-dataset-recording.png) |


In Datasets:

- Click New Dataset.
- Select the environment.
- Name the dataset and set an optional task.

Open the dataset and start recording:

- Click Start episode.
- Perform the task.
- Click Accept to keep an episode, or Discard to drop it.

Review early episodes for missing frames, incorrect joint traces, and incomplete task execution. See [Datasets](../how-to/datasets.md) for recording practice and import/export.

## 5. Train a model

| **Train a model**                           | **Model list**                                    |
| ------------------------------------------- | ------------------------------------------------- |
| ![Train a model](../assets/06-models-train.png) | ![Model list with training progress](../assets/06-models-list.png) |


In Models:

- Click Train model.
- Pick a dataset.
- Select a policy.
- Select a training target. Start with local training if the host meets the policy requirements.
- Click Train.

Watch the training job status in the Models page. A decreasing loss is not a substitute for behavioral evaluation.

## 6. Run inference

| **Run a model**               | **Model inference screen**                  |
| ----------------------------- | ------------------------------------------- |
| ![Run a model](../assets/07-inference-run.png) | ![Model inference screen](../assets/07-inference-screen.png) |


On a trained model:

- Click Run model.
- Select a backend.
- Select a device.
- Click Start.

The inference view opens where you can start and stop model-driven execution. Reset the scene to a known starting state, then begin a supervised trial. Stop if actions, camera mappings, or task behavior are unexpected.

**Expected result:** a reviewed dataset, a completed training job with model artifacts, and an observed trial in the matching environment.

## Next

- For setup details, continue with [Environments](../how-to/environments.md).
- For recording practice, see [Datasets](../how-to/datasets.md).
- For training details, see [Training](../how-to/training.md).
- For a full end-to-end walkthrough, see [Record, train, deploy](studio-workflow.md).
- To move the trained policy out of Studio, see [Studio to Runtime](studio-to-runtime.md).
