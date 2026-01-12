Landmarks are the root source,
Spatiotemporal + Kinematics are intermediate,
Symmetry + Stability are derived,
High-level features are composite for ML/clinical inference.

# Key Redundancy Notes
Velocity, Cadence, Step Length are mutually related:
velocity = step_length × cadence
Stride time ↔ cadence ↔ frequency are equivalent parameterizations
Asymmetry requires bilateral data
Stability proxies depend on pelvis/trunk motion + cycle timing

---
## Base Input
Landmarks = 2D/3D joint coordinates over time
Extracted from video frames at known FPS

## From Landmarks → Events
Landmark trajectories allow detection of gait events:
Heel strike (HS)
Toe-off (TO)
Mid-stance
Mid-swing

## From Events → Gait Cycles
Using event timing, we segment:
Steps
Strides
Stance / swing phases

## From Cycles → Spatiotemporal Features
Cycle segmentation enables:
Step time
Stride time
Stance % / Swing %
Double support %
Cadence (steps/min)
Stride frequency (1 / stride time)

## From Landmarks + Cycles → Spatial Metrics
Using pelvis + feet trajectories:
Step length (L/R)
Step width
Step width variability (CV)
COM-like lateral excursions (ML)

## From Spatial + Temporal → Speed Metrics
Velocity can be computed as:
velocity = step_length × cadence
or
pelvis displacement⁄time
Also supports:
Speed scaling (FGS − UGS)
Walking economy

## From Joint Landmarks → Kinematics
Joint angle trajectories (sagittal plane):
Hip ROM
Knee ROM
Ankle ROM
Timing of peaks (stance vs swing)

## From Kinematics → Symmetry Features
Left–right comparisons yield:
Step length asymmetry
Stance time asymmetry
ROM asymmetry indices

## From Pelvis/Trunk Motion → Stability & Balance
Pelvis/trunk trajectories → stability proxies:
Pelvis ML range
Pelvis vertical range
Trunk RMS
Harmonic ratios (optional)

### Derived High-Level Constructs
Combining previous feature blocks yields:
Gait phenotype / style
Speed adaptation strategy
Functional capacity
Fall-risk / pathology indicators
Aging signals
