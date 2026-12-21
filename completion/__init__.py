"""Geometry-driven completion for the VAD-GS trainer."""


def activate_kernels():
    """Select the two local extensions before importing the renderer or MVS."""
    import importlib
    import sys
    from pathlib import Path

    root = Path(__file__).resolve().parent / "cuda"
    for subdir, name in (("edge", "patchmatch_cuda"), ("riskdraw", "diff_gaussian_rasterization")):
        path = root / subdir
        sys.path.insert(0, str(path))
        module = importlib.import_module(name)
        if path not in Path(module.__file__).resolve().parents:
            raise ImportError(f"Expected {name} under {path}. Run bash completion/build.sh first.")
