# AGENTS.md

## Purpose

This repository contains the computer-vision pipeline for an undergraduate dual-arm human–robot handover project.

The system is intended to eventually process RGB-D data of a human holding a tray with two hands and produce representations suitable for a downstream robotic control or reinforcement-learning system.

The general pipeline is:

RGB / RGB-D Input
→ Segmentation
→ Hand + Tray Masks
→ RGB-D Projection
→ Segmented 3D Point Clouds
→ Point-Cloud Preprocessing
→ Feature Encoding
→ Downstream Robotics / RL

This repository is an experimentation and research platform. Components will change frequently as different CV models, cameras, preprocessing approaches, and point-cloud encoders are evaluated.

Therefore, maintainability, modularity, testability, and replaceability are more important than minimizing the number of files or lines of code.

---

# Core Engineering Principles

All changes to this repository must preserve good Python software-engineering practices.

Code should be:

- Pythonic
- modular
- readable
- maintainable
- testable
- reasonably simple
- explicit rather than magical
- easy for another student/researcher to understand

Follow PEP 8 conventions.

Use type hints for public functions and important internal functions.

Use concise docstrings where they add useful information.

Prefer clear code over clever code.

Do not overengineer.

---

# Architecture Must Remain Modular

The major subsystems are conceptually independent:

1. data acquisition / sources
2. segmentation
3. RGB-D projection
4. point-cloud processing
5. visualization
6. feature encoding
7. pipeline orchestration

Do not introduce unnecessary coupling between them.

A change to one subsystem should normally NOT require changes to unrelated subsystems.

For example:

Changing YOLO to another segmentation model should not require modifying point-cloud projection.

Changing SyntheticRGBDSource to RealSenseSource should not require modifying segmentation.

Changing PointNet++ to another encoder should not require modifying camera acquisition.

---

# Depend on Interfaces, Not Implementations

Where multiple implementations are expected, downstream code should depend on stable interfaces.

Examples include:

Segmenter

RGBDSource

PointCloudEncoder

Prefer:

    segmenter: Segmenter

over code that assumes:

    segmenter: YoloSegmenter

Prefer:

    source: RGBDSource

over downstream code that assumes RealSense-specific behavior.

Prefer:

    encoder: PointCloudEncoder

over pipeline code containing PointNet++ logic.

Do not create interfaces merely for abstraction's sake. Use them when replaceable implementations genuinely exist or are expected.

---

# Separation of Concerns

Each module, class, and function should have a clear responsibility.

Avoid "god classes" that:

- acquire images,
- run segmentation,
- create point clouds,
- preprocess them,
- visualize them,
- and run neural networks

inside one object.

Pipeline/orchestration code may coordinate these operations but should delegate actual processing to specialized modules.

---

# Processing and Visualization Must Be Separate

Visualization must not be embedded inside core algorithms.

Avoid:

    points = project_to_pointcloud(
        depth,
        mask,
        show=True,
    )

Prefer:

    points = project_to_pointcloud(
        depth,
        mask,
    )

    visualize_pointcloud(points)

Core functions should return data.

Visualization functions should consume that data.

This allows processing code to work in:

- unit tests,
- training,
- headless environments,
- future robot systems

without requiring a GUI.

---

# Human-Inspectable Intermediate Results

This repository is used for research and debugging.

Every major processing stage should remain independently inspectable.

Important intermediate results include:

- RGB frame
- depth frame
- segmentation overlay
- individual segmentation masks
- segmented depth
- raw point clouds
- processed point clouds
- encoder input
- feature vectors

When adding a new processing stage, consider how its input and output can be inspected independently.

Do not turn the pipeline into a black box.

Debug visualization should remain optional and separate from normal processing.

---

# Prefer Small Composable Functions

For mathematical/data transformations, prefer standalone functions where possible.

Examples:

    remove_invalid_points(points)

    sample_fixed_size(points, n)

    normalize_points(points)

instead of one large function such as:

    preprocess_everything(points)

unless a higher-level composition function simply calls the smaller operations.

Small functions make experiments and unit testing easier.

---

# Preserve Information

Do not silently discard information that may matter later.

For example, if point-cloud normalization changes:

- centroid
- scale
- coordinate system

return or store the transformation metadata when appropriate.

Do not destroy metric coordinates without making the transformation explicit.

Depth should have explicit units.

Prefer meters internally unless there is a documented reason otherwise.

---

# Coordinate Systems Must Be Explicit

Robotics software is highly sensitive to coordinate-frame mistakes.

Whenever adding or changing 3D processing, clearly distinguish coordinate systems such as:

- image pixel coordinates
- camera coordinates
- normalized point-cloud coordinates
- robot coordinates
- world coordinates

Do not silently mix them.

Functions performing coordinate transformations should document:

- input coordinate frame
- output coordinate frame
- units

---

# RGB and BGR Must Be Explicit

OpenCV commonly uses BGR.

Many ML models and visualization tools expect RGB.

Do not rely on implicit assumptions.

Whenever conversion occurs, make it explicit and easy to identify.

Avoid repeatedly converting between RGB and BGR unnecessarily.

---

# Depth Handling

Depth units must always be known.

Prefer storing depth internally in meters.

Validate:

- invalid values
- zero depth
- NaN
- infinity
- expected dimensions

Do not silently assume millimeters or meters.

When RealSense support is added later, convert sensor-specific depth units at the source boundary rather than spreading RealSense-specific assumptions through the pipeline.

---

# RealSense Isolation

When Intel RealSense support is eventually added:

RealSense-specific code should remain inside the relevant source/adapter module.

Do not spread:

    pyrealsense2

imports throughout the repository.

Ideally only the RealSense source module should know about the RealSense SDK.

The rest of the system should receive the generic RGBDFrame representation.

RealSense should remain an optional dependency unless there is a strong reason to change this.

---

# Segmentation Model Isolation

Model-specific segmentation code belongs inside its segmentation adapter.

For example:

YoloSegmenter

may understand Ultralytics APIs.

The rest of the pipeline should NOT.

Do not spread Ultralytics-specific result structures throughout the repository.

Convert model-specific outputs into the repository's common:

SegmentationResult

and:

SegmentationInstance

structures at the adapter boundary.

---

# Hand Instances

The intended scene normally contains:

- hand 0
- hand 1
- tray

Preserve individual hand instances.

Do not automatically merge all human hands into one mask.

Anatomical left/right labels should only be assigned when supported by a reliable method.

Do not assume:

left side of image = left hand.

If anatomical handedness is unknown, use neutral instance identifiers such as:

hand_0
hand_1

---

# Point-Cloud Encoder Isolation

PointNet++ is currently experimental.

Do not design the repository around the assumption that PointNet++ will definitely remain the final encoder.

The system should continue to support alternative encoders.

PointNet++ implementation details should remain inside its feature module.

Downstream pipeline code should interact through the generic PointCloudEncoder interface.

---

# Learned Features Are Not Automatically Meaningful

Do not describe an untrained PointNet++ feature vector as a meaningful robotic representation.

An untrained model can be used to test:

- tensor shapes
- execution
- interfaces
- integration

but not semantic representation quality.

Pretrained weights from unrelated datasets should not automatically be treated as suitable for human–robot handover.

Document training assumptions explicitly.

---

# Baselines Matter

Do not remove simple baseline methods merely because a more sophisticated neural model exists.

For example, SimpleGeometricEncoder may remain useful for:

- debugging
- comparison
- ablation studies
- validating the downstream pipeline

before learned features are introduced.

---

# CPU Compatibility

Current development is CPU-first.

Do not introduce CUDA as a requirement.

PyTorch code should work on CPU.

If optional GPU acceleration is added later, device handling should be explicit and should gracefully support:

    device = "cpu"

Avoid unconditional calls such as:

    tensor.cuda()

Prefer explicit device handling.

---

# Dependencies

Avoid adding dependencies unnecessarily.

Before introducing a new package, consider whether existing dependencies or the Python standard library can reasonably solve the problem.

If a new dependency is necessary:

1. add it to the appropriate dependency file,
2. explain its purpose,
3. ensure documentation remains correct.

Hardware-specific packages should preferably remain optional.

---

# Configuration

Do not scatter experiment settings throughout source code.

Values such as:

- model path
- confidence threshold
- image size
- device
- point count
- depth limits
- encoder dimension
- dataset location

should normally come from:

- configuration,
- CLI arguments,
- or explicit constructor arguments.

Do not hard-code user-specific absolute paths.

Use pathlib for filesystem paths.

---

# Scripts vs Library Code

The `scripts/` directory should contain thin entry points.

Scripts should:

1. parse arguments,
2. construct components,
3. call library code,
4. display/report results.

Scripts should NOT contain major reusable algorithms.

Reusable logic belongs under:

    src/cv_pipeline/

---

# Error Handling

Fail clearly when assumptions are violated.

Examples:

- RGB/depth dimensions do not match
- mask shape is incorrect
- camera intrinsics are invalid
- depth units are unknown
- input file does not exist
- point cloud is empty
- required model file is missing

Prefer informative exceptions over silent fallback behavior.

Do not catch broad exceptions merely to hide failures.

---

# Logging

Use Python logging for useful runtime information.

Avoid excessive print statements in library code.

CLI scripts may print concise user-facing results when appropriate.

Do not flood logs with per-frame information unless debug logging is enabled.

---

# Resource Management

Hardware resources must be released correctly.

Webcam capture should close even when execution fails.

Future RealSense pipelines must also shut down safely.

Use try/finally or context managers where appropriate.

Do not initialize cameras or large ML models at module import time.

---

# Testing Requirements

When modifying existing behavior:

- update existing tests if necessary,
- add tests for new model-independent logic,
- run relevant tests before considering the change complete.

Core unit tests should NOT require:

- webcam access
- RealSense hardware
- CUDA
- internet access
- automatic model downloads

Hardware and model integration tests should be clearly separated.

---

# Mathematical Code Must Be Tested

Functions involving:

- RGB-D projection
- coordinate transformation
- normalization
- sampling
- geometric calculations

should have deterministic tests whenever practical.

Prefer synthetic known inputs where the expected result can be calculated directly.

---

# Avoid Breaking Working Interfaces

Before modifying an existing public class/function:

1. inspect where it is used,
2. determine whether the change is actually necessary,
3. preserve backward compatibility when reasonable,
4. update all affected tests and documentation.

Do not casually rename or restructure public interfaces.

If a breaking change substantially improves the architecture, make the change consistently and explain it.

---

# Refactoring Rule

Do not stack workaround after workaround onto poor architecture.

If a requested feature exposes an architectural problem:

1. identify the problem,
2. make the smallest useful refactor,
3. preserve tests,
4. then implement the feature.

However, do not perform large unrelated refactors while implementing a small feature.

Keep changes focused.

---

# Before Adding New Code

Before implementing a requested change:

1. inspect the relevant existing modules,
2. understand the existing interfaces,
3. check existing tests,
4. reuse existing utilities when appropriate,
5. decide where the new responsibility belongs.

Do not create duplicate functionality simply because an existing implementation was not inspected first.

---

# After Changing Code

After a meaningful change:

1. run relevant tests,
2. check imports,
3. check type/shape assumptions,
4. verify configuration examples,
5. verify documentation if user-facing behavior changed.

If something cannot be tested because hardware or external model weights are unavailable, state this explicitly.

Do not claim something was tested if it was not.

---

# Documentation Maintenance

README and example commands should remain synchronized with the code.

When changing:

- CLI arguments
- configuration names
- file structure
- required dependencies
- data formats

update the documentation in the same change.

Do not leave outdated examples.

---

# Comments and Docstrings

Do not explain obvious Python syntax with comments.

Bad:

    # Loop through points
    for point in points:

Prefer comments explaining WHY something unusual is necessary.

Docstrings should describe important:

- inputs
- outputs
- units
- shapes
- coordinate frames
- assumptions

especially for CV and point-cloud functions.

---

# Array and Tensor Shapes

Shape assumptions should be explicit.

Examples:

    image: H × W × 3
    depth: H × W
    mask: H × W
    points: N × 3
    batched_points: B × N × 3
    features: B × D

Validate important boundaries.

Avoid unexplained transposes or reshapes.

---

# NumPy and PyTorch Boundaries

Keep conversions explicit.

Avoid repeatedly converting between NumPy arrays and PyTorch tensors.

Prefer NumPy for:

- camera data
- masks
- geometric processing

unless tensor operations provide a clear advantage.

Use PyTorch primarily at learned-model boundaries.

Document expected dtype where important.

---

# Performance

Correctness and architecture currently matter more than maximum performance.

However:

- avoid obviously unnecessary copies,
- avoid repeatedly loading models,
- avoid unnecessary RGB/BGR conversions,
- avoid unnecessary tensor conversions,
- avoid processing frames that will immediately be discarded.

Do not sacrifice clarity for micro-optimizations.

Measure before performing significant optimization.

---

# Research Flexibility

This repository will be used for experimentation.

When adding an algorithm, avoid making it impossible to compare alternatives.

For example, it should remain possible to compare:

- segmentation models,
- sampling methods,
- normalization strategies,
- different numbers of points,
- geometric features,
- PointNet++,
- future point-cloud encoders.

Prefer configuration and interchangeable components over hard-coded research choices.

---

# Human Inspectability

When introducing a new transformation, ask:

"How can the researcher verify that this stage is behaving correctly?"

Where appropriate, provide:

- visualization,
- statistics,
- saved debug output,
- deterministic tests.

Do not require visual output during normal operation, but keep inspection easy.

---

# Simplicity Rule

If two designs satisfy the requirements equally well, prefer the simpler design.

A good research codebase should be easy to modify without understanding unnecessary infrastructure.

Architecture exists to make experimentation easier, not to demonstrate design patterns.

---

# Definition of Done

A change is complete when:

1. it works for the requested use case,
2. it respects existing architectural boundaries,
3. relevant tests pass,
4. important intermediate results remain inspectable,
5. new assumptions are documented,
6. configuration/documentation is updated if necessary,
7. no unnecessary coupling has been introduced,
8. CPU compatibility is preserved unless explicitly changed,
9. hardware-independent functionality remains testable without physical hardware.

When uncertain between a quick implementation and a slightly cleaner modular implementation, prefer the clean modular implementation as long as it does not introduce unnecessary complexity.