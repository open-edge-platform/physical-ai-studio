---
sidebar_position: 1
---

# Environments

In Physical AI Studio, an environment combines:

- Robots (follower + teleoperator)
- Cameras

Datasets and model runs depend on this setup. An environment establishes the hardware context for recording and for subsequent model execution.

## 1. Add robots

| **SO101 Leader robot**                                     | **Trossen WidowX AI follower robot**                                 | **Robots list**                           |
| ---------------------------------------------------------- | -------------------------------------------------------------------- | ----------------------------------------- |
| ![Setup a new SO101 Leader robot](../assets/04-robots-new-so101-leader.png) | ![Setup a new WidowXAI follower robot](../assets/04-robots-new-widowxai-follower.png) | ![List of configured robots](../assets/04-robots-list.png) |


Open the Robots section and click to add a robot. Select the correct robot integration from the catalog, then configure its serial port, network address, or transport identity as required by the integration. What you see in the UI depends on the robot type.

A **follower** executes actions during teleoperation or inference. A **leader** provides input for teleoperation.

Stable serial paths such as `/dev/serial/by-id/...` are preferable to enumeration-dependent device names when supported. Do not grant unrestricted device permissions as a workaround; configure access for the Studio process or container.

### SO101 setup

| **SO101 Motor Setup**                                                | **SO101 Calibration**                            | **SO101 Verification**                                   |
| -------------------------------------------------------------------- | ------------------------------------------------ | -------------------------------------------------------- |
| ![Set up motors on an off-the-shelf SO101 robot](../assets/04-so101-motor-setup.gif) | ![Calibrate your SO101 robot](../assets/04-so101-calibration.gif) | ![Verify calibration was successful](../assets/04-so101-verification.png) |


For SO101, the UI can guide you through a setup wizard. If you have not configured your SO101 control board yet, the UI helps you set up the motors and calibrate the arm. After calibration, move the arm to verify that its motion matches the on-screen visualization.

You may also choose to skip verification if you have previously calibrated the arm. In this case we read the calibration values from the control board.

### Trossen WidowX AI setup

| **Trossen WidowX AI follower robot**                                 |
| -------------------------------------------------------------------- |
| ![Setup a new WidowXAI follower robot](../assets/04-robots-new-widowxai-follower.png) |

To configure your Trossen WidowX AI arms, provide their IP addresses and verify that the arms can connect before saving.

### Bimanual Trossen WidowX AI setup

| **Bimanual Trossen WidowX AI setup**                                      |
| ------------------------------------------------------------------------- |
| ![Setup a new bimanual WidowXAI follower robot](../assets/04-robots-new-bimanual-widowx-ai.png) |


## 2. Add cameras

| **New USB Camera**                                   | **Cameras list**                            |
| ---------------------------------------------------- | ------------------------------------------- |
| ![Setup a new overview camera](../assets/04-cameras-new-overview.png) | ![List of configured cameras](../assets/04-cameras-list.png) |


Open Cameras and add each camera you need. The UI supports multiple camera drivers and only shows what is available.

Identify each device by its persistent ID or serial where available. During setup, confirm:

- You selected the correct device.
- Resolution and FPS look right.
- The preview feed is correct before saving.

We often use 640 x 480 at 30 FPS. Physical AI Studio models resize images internally, so higher camera resolutions may not improve training and can consume more disk space.

Label views by purpose, such as `wrist` and `overview`, and retain those names for training and deployment.

## 3. Create environment

| **New environment**                          | **Environment list**                       |
| -------------------------------------------- | ------------------------------------------ |
| ![Setup a new environment](../assets/04-environment-new.png) | ![List of environments](../assets/04-environments-list.png) |


Open Environments and create a new one.

In the form, you will:

- Select the follower robot.
- Select the teleoperator (leader) robot.
- Add one or more cameras.
- Save the environment.

After saving, open the environment and verify all robots and cameras appear as expected. Confirm that the recorded state and action features and the joint ordering match the intended robot: a different robot with the same number of joints is not interchangeable.

Changing camera placement, joint units, or robot calibration changes the learning problem. Keep a record of environment changes and evaluate whether existing datasets and models remain compatible.

## Add a robot or camera integration

Studio discovers robot and camera integrations through plugins. See [Plugins](plugins.md) to install a curated plugin from the UI, [Robot plugins](../development/robot-plugins.md) or [Camera plugins](../development/camera-plugins.md) to develop your own, and [Robot plugin architecture](../explanation/robot-plugin-architecture.md) for the internal design.

## Next

- Continue with recording in [Datasets](datasets.md).
- For remote serial devices, see [Virtual USB ports](virtual-usb-ports.md).
