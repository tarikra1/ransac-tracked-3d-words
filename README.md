# RANSAC Tracked 3D Words (`ransac-tracked-3d-words`)

[![CI](https://github.com/tarikra1/ransac-tracked-3d-words/actions/workflows/ci.yml/badge.svg)](https://github.com/tarikra1/ransac-tracked-3d-words/actions/workflows/ci.yml)
[![Release](https://img.shields.io/github/v/release/tarikra1/ransac-tracked-3d-words?include_prereleases)](https://github.com/tarikra1/ransac-tracked-3d-words/releases)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-3776AB.svg)](pyproject.toml)

> Optical-flow Lucas-Kanade & RANSAC planar homography camera analyzer and brushed-silver 3D extruded typography compositor for moving footage in pure Python.

---

## Why `ransac-tracked-3d-words` Exists

Placing camera-tracked 3D extruded titles onto moving real-estate, drone, or lifestyle footage normally requires heavy commercial NLE 3D camera-tracker plugins. `ransac-tracked-3d-words` uses Lucas-Kanade pyramidal optical flow, Canny/Hough perspective line detection, and RANSAC planar homography inlier scoring to evaluate floor and wall stability, recommend optimal 3D placement trajectories, and composite anisotropic brushed-metal extruded words with soft ground shadows.

---

## Architecture

```mermaid
flowchart LR
    A["Moving Drone / Gimbal Footage"] --> B["Floor & Wall Pyramid LK Optical Flow"]
    B --> C["RANSAC Planar Homography Inlier Scorer"]
    C --> D["Placement Recommender (Floor / Rail / Wall / Behind-Head)"]
    D --> E["Anisotropic Brushed-Silver 3D Extrusion + Cast Shadow"]
    E --> F["Motion-Tracked Composite MP4"]
```

---

## Installation

```bash
# Core lightweight CLI & library
pip install git+https://github.com/tarikra1/ransac-tracked-3d-words.git

# Local editable development setup with test suite
git clone https://github.com/tarikra1/ransac-tracked-3d-words.git
cd ransac-tracked-3d-words
pip install -e ".[dev]"
```

Optional runtime extras (when applicable):

```bash
pip install "ransac-tracked-3d-words[cv]"
```

---

## Quick Start

### Command-Line Interface (`tracked-3d-words`)

```bash
# Inspect version and structured package diagnostics
tracked-3d-words --version
tracked-3d-words --info-json

# Analyze camera motion & planar homography stability to pick the best 3D placement mode
tracked-3d-words check ./gimbal_walkthrough.mp4 --json

# Render a standalone brushed-silver 3D extruded word asset with alpha channel
tracked-3d-words render-word "LUXURY VILLA" --out ./word_3d.png --depth 24
```

### Python API

```python
import ransac_tracked_3d_words

print(ransac_tracked_3d_words.__version__)
```

---

## Maintainer Workflow & OpenAI Codex Automation

This repository includes an explicit [`AGENTS.md`](AGENTS.md) operational contract designed for **OpenAI Codex** and automated maintainer workflows:

- **Automated Pull Request Verification:** Multi-version Python matrix (`3.10`, `3.11`, `3.12`) executes `pytest` on every push and pull request via [`.github/workflows/ci.yml`](.github/workflows/ci.yml).
- **Zero-Touch Tag & Release Publishing:** Merging a version bump into `main` triggers [`.github/workflows/release.yml`](.github/workflows/release.yml) to verify tests, create an annotated Git tag, and publish official GitHub Release notes.
- **Triage & Security Guardrails:** Contributors and Codex agents follow strict zero-PII, cross-platform path portability, and deterministic unit-test coverage rules documented in [`AGENTS.md`](AGENTS.md) and [`CONTRIBUTING.md`](CONTRIBUTING.md).

---

## Running Tests

```bash
pytest
```

## License

Released under the [MIT License](LICENSE). Maintained by [@tarikra1](https://github.com/tarikra1).
