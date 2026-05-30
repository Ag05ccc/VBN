# VNS (Visual Navigation System) — Project Context

## What This Project Is

A Visual Navigation System for a fixed-wing UAV startup. The goal is GPS-denied or GPS-resilient autonomous navigation using a downward-looking (BEV) camera matched against a pre-built satellite imagery tile database for absolute geo-localization.

**Core pipeline:** BEV camera frame → DINOv2 feature extraction → satellite tile matching → position estimate → Kalman filter fusion → continuous navigation solution.

The eventual goal is to replace or supplement GPS in the autopilot stack (PX4/ArduPilot), injecting position estimates via MAVLink.

## Architecture Decisions Made

- **Feature extraction backbone:** DINOv3 (ViT-L/16, SAT-493M satellite-pretrained) is the current standard for both the low_rate VLAD descriptor path and the high_rate patch-correlation tracker (`DINOv3PatchExtractor` / `DINOv3VladExtractor` in `vns/features/dinov3_extractor.py`). DINOv2 (`vns/features/patch_extractor.py`) was the initial backbone and is still selectable for comparison. The backbone is a feature extractor only — pose estimation and localization are handled by downstream geometric/matching modules consuming its patch-level feature maps.
- **Matching frontend:** aero-vloc (`prime-slam/aero-vloc`) — Python framework benchmarking SALAD/SelaVPR/AnyLoc on aerial imagery as the DINOv2-based place recognition layer.
- **Fusion (prototype):** filterpy for Kalman fusion during prototyping.
- **Fusion (design reference):** Ninjtheturtle's ESKF (`Ninjtheturtle/Sensor-Fusion-State-Estimator`) — C++17, 15-state Error-State Kalman Filter, RK4 integration, Mahalanobis χ² gating, Joseph form covariance. Use this architecture as the blueprint when porting to production.
- **Integration reference:** GISNav (`hmakelin/gisnav`) for later production-phase PX4 autopilot integration (GPS injection via micro-ROS uORB).
- **Flight simulation:** JSBSim for fixed-wing dynamics. UE5/AirSim deferred until the algorithm track is stable.

## Key Technical Principles

- DINOv2 does NOT do pose estimation. It produces features. Downstream modules (SALAD, SelaVPR, LightGlue) handle retrieval and alignment.
- Visual-inertial odometry frameworks (OpenVINS, VINS-Fusion, ORB-SLAM3) solve a different problem (frame-to-frame relative tracking). Our system does absolute place recognition against a satellite database. Don't try to graft our pipeline into VIO architectures.
- IMU alone cannot substitute for GPS: accelerometer double-integration causes quadratic position error growth, gyroscope drift causes cubic error growth. An external absolute position reference is always required.
- The closest published precedent is Shetty & Gao (ICRA 2019) — fused satellite-matched positions with visual-inertial odometry via Kalman filter. No public code exists.

## Development Philosophy

- **Simulation-first, hardware-later.**
- **Two-track parallel approach:** Algorithm track (Python prototyping, immediate) + Simulation track (UE5 ramp-up by 1-2 engineers, converging around month 5-6 via TCP/ZeroMQ bridge).
- **Phased architecture:** Prototype with Python tools → migrate to production-grade C++.
- Prefer concrete, step-by-step plans over open-ended exploration.
- Prefer simplification over unnecessary complexity.

## 10-Day Prototype Plan

1. **Day 1-2:** Download satellite tiles (e.g., Google/Bing/Mapbox), build tile database indexed by GPS coordinates.
2. **Day 3-4:** DINOv2 feature extraction pipeline. Extract and store embeddings for all tiles. Build FAISS index over all stored features, return top-k matching tiles with GPS coordinates.
3. **Day 5-6:** Synthetic UAV views — apply random perspective transforms (OpenCV warpPerspective) to satellite tiles simulating different altitudes/orientations. Test matching accuracy.
4. **Day 7-8:** JSBSim integration — fixed-wing model flying waypoint route, extract lat/lon/heading per timestep, crop synthetic camera view, feed to DINOv2 matcher.
5. **Day 9:** Kalman Filter fusion (filterpy). State = [lat, lon, vel_north, vel_east]. Prediction = JSBSim velocity. Update = DINOv2 position estimates.
6. **Day 10:** Evaluation — RMSE, CEP50/CEP90, visualizations, failure case analysis.

## Key Repos & Tools

| Component | Tool | Role |
|-----------|------|------|
| Feature extraction | DINOv2 (ViT backbone) | Patch-level & image-level features |
| VPR/matching (prototype) | aero-vloc | Benchmarks DINOv2 VPR methods for aerial |
| VPR methods | SALAD, SelaVPR, AnyLoc, CricaVPR, BoQ | DINOv2 aggregation for place recognition |
| Fusion (prototype) | filterpy | Simple KF in Python |
| Fusion (design ref) | Ninjtheturtle ESKF | 15-state ESKF in C++17 |
| Flight sim | JSBSim | Fixed-wing dynamics |
| Autopilot integration | GISNav | Camera→map→PX4 GPS injection |
| Autopilot stacks | PX4, ArduPilot | MAVLink injection target |
| Future sim | Cosys-AirSim + UE5 + Cesium for Unreal | Photorealistic terrain rendering |

## Key Datasets

- **UAV-VisLoc** — includes fixed-wing images, multi-altitude, diverse terrain
- **GTA-UAV (Game4Loc)** — 33K drone images at 80-650m altitude from GTA V, paired with satellite tiles
- **University-1652** — 1,652 buildings, drone↔satellite benchmark
- **ALTO** — ~260km helicopter trajectories, longest aerial VPR benchmark
- **Boson-nighttime** — UAV thermal for nighttime operations

## Team Context

- Engineers have 5+ years experience but no Unreal Engine background.
- One person can do the 10-day Python prototype.
- 1-2 engineers ramp up on UE5 + Cesium in parallel.

## Future Milestones

- Decide MAVLink injection method for feeding VNS output into PX4/ArduPilot EKF
- Convergence of algorithm + simulation tracks around month 5-6
- Phase 2: JSBSim deeper integration for fixed-wing physics fidelity
- Phase 3: 3D Gaussian Splatting for sim-to-real transfer

## Code Style & Conventions

- Python 3.10+ for all prototype code
- PyTorch for DINOv2 inference
- NumPy/OpenCV for image processing
- Use type hints
- Prefer functional, modular code — each pipeline stage should be independently testable
