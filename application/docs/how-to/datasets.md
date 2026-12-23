---
sidebar_position: 2
---

# Datasets

| **Create a new dataset**              | **Dataset overview**                        | **Dataset recording**                 |
| ------------------------------------- | ------------------------------------------- | ------------------------------------- |
| ![Create a new dataset](../assets/05-datasets-new.png)  | ![Dataset overview](../assets/05-dataset-review-episode.png) | ![Record episodes](../assets/05-dataset-recording.png) |


This guide covers what users do in the UI to collect, review, import, and export demonstration episodes.

Studio stores demonstrations in [LeRobot v3](https://huggingface.co/docs/lerobot/lerobot-dataset-v3) format. A dataset contains episodes plus metadata describing tasks, observations, actions, and sampling rate.

## 1. Create a dataset

Create a dataset, give it a name, and optionally set a default task. The selected environment is used when recording episodes.

### Import a dataset

| **Upload dataset**                        | **Import dataset**                 |
| ----------------------------------------- | ---------------------------------- |
| ![Upload dataset](../assets/05-dataset-import-upload.png) | ![Import dataset](../assets/05-dataset-import-dataset.png) |


Alternatively, you can import a LeRobot v3 dataset or a dataset exported from Physical AI Studio. After upload, provide a name and select the default task and environment.

Check feature names, units, ordering, and camera mappings before training. Do not associate an unrelated dataset with a robot just because tensor dimensions agree.

## 2. Open recording mode

| **No episodes yet**                     | **Dataset recording**                      |
| --------------------------------------- | ------------------------------------------ |
| ![No episodes yet](../assets/05-no-episodes.png) | ![Recording an episode](../assets/05-dataset-recording.png) |


Before you start recording episodes, make sure that both the follower and leader arms are free to move. Once you start recording, the follower arm follows the same movements as the leader.

Recording camera footage requires a usable video encoder in the Studio backend's PyAV/FFmpeg libraries. If Studio reports that no video encoder is available, check the backend's PyAV installation and codec support.

From your dataset page, start recording by clicking Add episode. Once your environment has finished loading you will see your camera feeds as well as a visualization of your follower robot.

In the top right you can also see the total episodes recorded in your dataset. We recommend recording at least 50 episodes before you start training a model.

Typically recording episodes is done in a loop:

1. Reset your physical scene and robot to a known starting state.
2. Enter or confirm the task.
3. Click Start episode and demonstrate the complete task.
4. Click Accept or Discard.
5. Review recordings before committing to a long collection session.

Keyboard shortcuts in recording view:

- Right arrow: Start episode or Accept.
- Left arrow: Discard.

:::tip

You can resize and close the camera and robot panels.

:::

Check image quality, timestamp consistency, missing frames, joint traces, and task labels. Cover useful variations in object position and lighting. The 50-episode recommendation is a starting point; the required amount depends on task complexity and policy and is not a success threshold.

## 3. Review datasets

| **Review an episode**                        | **Remove episode from dataset**                        | **Export dataset**                | **Rename dataset**                |
| -------------------------------------------- | ------------------------------------------------------ | --------------------------------- | --------------------------------- |
| ![Review an episode](../assets/05-dataset-review-episode.png) | ![Remove episode from dataset](../assets/05-dataset-remove-episode.png) | ![Export dataset](../assets/05-dataset-export.png) | ![Rename dataset](../assets/05-dataset-rename.png) |


After you've finished recording your episodes you may review each individual episode. Episodes can be replayed in the UI and a graph of the joint states is shown to help you find bad episodes.

Remove unsuitable demonstrations deliberately. Preserve a backup before destructive curation, and record the dataset version used for each experiment.

### Export dataset

At any time you may export a dataset in LeRobot v3 format. You can import this back into Physical AI Studio on another system, use [physicalai-train](https://github.com/open-edge-platform/physical-ai-studio/tree/main/library) or [lerobot](https://huggingface.co/docs/lerobot/index) to train models using your dataset outside of Studio.

Preserve metadata and video/data shards together. Exporting locally does not publish the dataset; remote training and optional Hub publishing are separate transfers. See [Storage and data privacy](../explanation/storage.md).

### Rename datasets

Use Edit dataset name when:

- A name is too generic.
- You want clearer versioning for experiments.

Keep names easy to scan in tabs and model-training pickers.

## Next

- Start training in [Training](training.md).
- Prepare a [backup](backup.md) before curating or moving datasets.
