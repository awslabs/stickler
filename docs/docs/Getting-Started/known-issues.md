# Known Issues

## `pip install` tries to compile NumPy and fails

**When:** Linux with glibc older than 2.28, such as Amazon Linux 2 or SageMaker Notebook Instances (classic), on Python 3.11 or later.

**Why:** NumPy 2.3 and later publish Linux wheels only for glibc 2.28 and newer, so pip falls back to building from source, which needs a newer compiler.

**Fix:** use either of these.
- Install a NumPy with a wheel for your platform first: `pip install "numpy<2.3"`, then `pip install stickler-eval`.
- Use an image with glibc 2.28 or newer, such as SageMaker Studio or Ubuntu 22.04.
