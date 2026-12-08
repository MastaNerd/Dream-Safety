# Dream Safety

<p align="center">
  <img src="docs/dream-safety.png" alt="Dream Safety" width="440">
</p>

<!--
Intro video, full width, directly under the title. This is the hero.
To make it play on GitHub:
1. Open this README in GitHub's web editor.
2. Drag DreamSafetyIntroVideo.mp4 onto the paragraph below.
3. Leave the player GitHub inserts. Do not commit the mp4.
YouTube fallback: replace the paragraph with
[![Dream Safety intro](https://img.youtube.com/vi/VIDEO_ID/maxresdefault.jpg)](https://www.youtube.com/watch?v=VIDEO_ID)
-->

<p align="center">
  <strong>Intro video.</strong> Drag <code>DreamSafetyIntroVideo.mp4</code> onto this line in GitHub's README editor. GitHub will drop a player here.
</p>

Detects a handgun on a live camera feed and shows the alert, with a floor-plan location, on a dashboard.

[![Python](https://img.shields.io/badge/Python-3-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![YOLOv8](https://img.shields.io/badge/YOLOv8-Ultralytics-111111)](https://docs.ultralytics.com/)
[![Next.js](https://img.shields.io/badge/Next.js-14-000000?logo=next.js)](https://nextjs.org/)
[![Create-X Startup Launch, Spring 2026](https://img.shields.io/badge/Create--X-Startup%20Launch%2C%20Spring%202026-003057)](https://create-x.gatech.edu/node/11681)

[Website](https://stoppingschoolshootings.com) · [Create-X](https://create-x.gatech.edu/node/11681) · [Demo](#demo)

## The problem

In a school emergency, the minutes between the first sign of danger and the arrival of help are when people get hurt. Staff often hear about an incident from a call or an alarm, then still have to find which hall or room it is in. Cameras that are already on the walls can carry that location as soon as a weapon is in view.

## What it does

An operator watches one dashboard.

1. A camera feed is checked for a handgun.
2. If the model reports one, the dashboard shows that frame, the camera name, and the matching spot on a floor plan.
3. If the face in the frame matches an enrolled photo, the alert includes that person's name. `detection/faces/Richie.jpg` is the sample enrollment. The name on the alert is the file name.

## Demo

<!--
Product demo. Drag ModelDemo(1).mp4 onto the paragraph below in GitHub's README editor.
GitHub inserts a player. Do not commit the mp4.
YouTube fallback:
[![Dream Safety demo](https://img.youtube.com/vi/VIDEO_ID/maxresdefault.jpg)](https://www.youtube.com/watch?v=VIDEO_ID)
-->

> **Product demo.** Drag `ModelDemo(1).mp4` onto this line in GitHub's README editor. GitHub will drop a player here.

Screenshots of the dashboard are not in the repo yet. Add these under `docs/` and drop the same files into this section:

1. `docs/dashboard-overview.png` — the main dashboard
2. `docs/dashboard-alert.png` — an alert on the floor plan
3. `docs/dashboard-camera.png` — the camera view with a detection

## Traction

- [Create-X Startup Launch, Spring 2026](https://create-x.gatech.edu/node/11681)
- Pilots with 3 schools in Greater Boston and Atlanta

## Architecture

The demo runs on one machine. A Python process reads the webcam, runs the models, and sends JSON over a WebSocket. The Next.js app is the dashboard. The floor plan and the navigation graph live in `maps/`.

```mermaid
flowchart LR
  camera[Camera]
  service[Detection_service]
  handgun[YOLOv8n_handgun]
  face[SCRFD_and_ArcFace]
  pose[MediaPipe_pose]
  socket[WebSocket]
  dashboard[Nextjs_dashboard]
  floorplan[Floor_plan_and_graph]

  camera --> service
  service --> handgun
  service --> face
  service --> pose
  service --> socket
  socket --> dashboard
  floorplan --> service
  floorplan --> dashboard
```

There is no Docker, Kubernetes, or AWS configuration in this repository.

<!-- TODO: If the detection service was also deployed with Docker on AWS or Kubernetes, describe that setup here and add the manifests. This repo does not contain them. -->

## Technical details

**Handgun detection.** Ultralytics YOLOv8n, trained in PyTorch. The checkpoint has one class, `handgun`. The file is `detection/best.pt`. It is not in git.

**Face re-identification.** SCRFD finds a face. ArcFace compares it with the photos in `detection/faces/`. The sample photo is `Richie.jpg`. Both models are ONNX files downloaded by `detection/download.sh`.

**Pose.** MediaPipe pose is used when tying a face to a weapon detection.

**Dashboard.** Next.js, one page, in `web/`. It connects to `ws://localhost:8766` unless `NEXT_PUBLIC_WEBSOCKET_URL` is set. The map is drawn in the browser from `web/public/BMHS_FloorPlan.JPG` and `web/public/BMHS_FloorPlan_combined.gexf`.

**Alerts.** Detection results stay on this dashboard. The lockdown and 911 controls are part of the demo screen and are not connected to an outside service.

**Pathfinding.** `maps/pathFinder.py` and the detection service can compute a route on the floor-plan graph. The dashboard also computes a route in the browser.

## Results

We reported about 35% faster response times from the school pilots.

<!-- TODO: Add how the 35% response-time figure was measured. This repository does not include that write-up. -->

## Run it locally

Model weights are downloaded separately. The sample face photo is already in `detection/faces/`.

```bash
cd detection
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
./download.sh
```

Put the handgun checkpoint at `detection/best.pt`. Add more `.jpg` or `.png` files to `detection/faces/` if you want other people enrolled. The file name is the name shown on an alert.

```bash
python integrated.py
```

The service listens on `localhost:8766`. Host and port come from `DETECTION_WEBSOCKET_HOST` and `DETECTION_WEBSOCKET_PORT` in a `.env` file at the repo root. See `.env.example`. Press `c` to cycle the camera label. Press `q` to quit.

In another terminal:

```bash
cd web
cp .env.example .env.local
npm install
npm run dev
```

Open the URL Next prints. The dashboard and the detection service have to use the same WebSocket address.

`requirements.txt` pins the versions this project used, including Torch 2.0.1. On a current Python you may need a newer Torch build that still installs Ultralytics.

## Status

Dream Safety was active from February 2025 to July 2026. The company is no longer active. This repository documents what we built.
