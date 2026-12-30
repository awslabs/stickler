---
description: "Installation problems on specific platforms, and how to fix them."
---

# Known Issues

## `pip install` tries to compile NumPy and fails

**When:** Linux with glibc older than 2.28, such as Amazon Linux 2 or SageMaker Notebook Instances (classic), on Python 3.11–3.13 (Python 3.14 has no prebuilt NumPy wheel for glibc < 2.27).

**Why:** NumPy 2.3 and later (and some newer dependency releases such as RapidFuzz 3.14+) publish Linux wheels only for glibc 2.28 and newer, so pip falls back to building from source, which needs a newer compiler.

**Fix:** use either of these.

- Install prebuilt wheels only: `pip install --only-binary=:all: stickler-eval` (or pin `pip install "numpy<2.3" "rapidfuzz<3.14"` first).
- Use an image with glibc 2.28 or newer, such as SageMaker Studio or Ubuntu 22.04.
