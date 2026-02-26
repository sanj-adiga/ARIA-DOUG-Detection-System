# Sprint 2 Product Increment

## Sprint 2 Deployment-Ready Increment for Distress Detector

## Overview
The Sprint 2 product increment represents an integrated, end-to-end, deployment-ready version of the drone-based distress detection system. This increment consolidates all our work into a single operational system that can be executed by realistic users in a realistic event-monitoring environment.
The system supports live aerial monitoring, real-time computer vision inference, alert generation, and human-in-the-loop verification, forming a complete operational pipeline suitable for large public gatherings.

## Core User Journey (End-to-End Flow)
The drone autonomously flies a predetermined patrol pattern around an event venue.
A live video feed is streamed to the ground station.
Computer vision models run on the incoming feed to:
Detect people within the scene
Analyze posture (standing, sitting, lying)
Incorporate crowd density context to assess potential distress
When a potential distress case is detected, an alert is generated and displayed on the ground station dashboard.
A human operator manually verifies the alert to confirm whether it is a true positive.
Upon confirmation, a notification is sent to EMT or security personnel for response.
This workflow ensures accuracy, accountability, and safe deployment by maintaining a human-in-the-loop decision process.

## Key Features Added or Integrated in Sprint 2
In this sprint we integrated a multi-model perception pipeline combining posture detection and crowd density estimation. We also reduced false positives through contextual filtering and confidence thresholds. We have integrated the separate mini-systems into one stable end-to-end pipeline from drone feed to alert visualization. We added a manual alert verification interface for ground station operators. Lastly, we built a modular architecture supporting future prioritization and severity classification.

## Deployment Environment
Backend: Flask-based Python server exposing REST API endpoints
Execution: Deployed locally on the ground station (localhost). Refer to prototypes/drone_dashboard README file for further instructions.
Networking: Ground station connected directly to the Raspberry Pi network (non-WiFi, closed network)
Runtime Context: Designed for on-device inference with no cloud dependency in Sprint 2. This deployment configuration prioritizes low latency, reliability, and independence from congested public networks typically found at large events. 

