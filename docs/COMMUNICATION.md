# Communication Boundary

The communication layer defines stable messages between VNS modules and future external systems.

Path:

```text
vns/communication/messages.py
```

## Current Messages

- `NavigationState`
  - vehicle state from simulator or autopilot
- `CameraFrameRequest`
  - request to render/capture a camera frame
- `LocalizerEstimate`
  - GPS-like estimate produced by visual localization
- `AutopilotCommand`
  - command payload for future PX4/ArduPilot adapters

## Purpose

The goal is to keep autopilot integration outside the matcher and simulator internals.

The intended flow is:

```text
Simulator/autopilot -> NavigationState
NavigationState -> camera frame
camera frame -> localizer
localizer -> LocalizerEstimate
LocalizerEstimate -> AutopilotCommand
```

## Example

```python
from vns.communication.messages import AutopilotCommand, LocalizerEstimate

estimate = LocalizerEstimate(
    t_sec=12.0,
    lat=41.0,
    lon=29.0,
    error_m=20.0,
    status="accepted",
)

command = AutopilotCommand.gps_injection(estimate)
```

The adapter that talks to PX4/ArduPilot should consume `AutopilotCommand`; it should not reach into matcher internals.
