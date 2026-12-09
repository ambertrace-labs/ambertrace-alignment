# `ambertrace-rlvr` → renamed to [`ambertrace-alignment`](https://pypi.org/project/ambertrace-alignment/)

**`ambertrace-rlvr` has been renamed to `ambertrace-alignment`.**

This package is a transitional alias: installing it just installs `ambertrace-alignment`.
Please switch to:

```bash
pip install ambertrace-alignment
```

The old **import** name also keeps working — `import ambertrace_rlvr` (and submodules such as
`ambertrace_rlvr.math_env`) forward to `ambertrace_alignment` via a compatibility shim that emits a
`DeprecationWarning`. Update your imports to `ambertrace_alignment`; the alias will be removed in a
future release.

Source and docs: https://github.com/ambertrace-labs/ambertrace-alignment
