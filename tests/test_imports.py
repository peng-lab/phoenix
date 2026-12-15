"""Every submodule should at least be importable given its documented extras."""

import importlib

import pytest


@pytest.mark.parametrize(
    "module_name, extra_deps",
    [
        ("phoenix.datasets.h5py_dataset", ["h5py"]),
        ("phoenix.datasets.zarr_dataset", ["spatialdata"]),
        ("phoenix.helpers.demo_plot", []),
        ("phoenix.helpers.inference", []),
        ("phoenix.helpers.segmentor", ["openslide", "instanseg", "skimage"]),
        ("phoenix.models.flow_simple", []),
        ("phoenix.trainers.mixer_trainer", ["pytorch_lightning"]),
    ],
)
def test_importable_with_base_install(module_name, extra_deps):
    """These modules only need the base install (torch, h5py, spatialdata, ...)."""
    pytest.importorskip("torch")
    for dep in extra_deps:
        pytest.importorskip(dep)
    importlib.import_module(module_name)


@pytest.mark.parametrize(
    "module_name, required",
    [
        ("phoenix.models.flow_llama3", ["apex", "flash_attn", "xformers"]),
        ("phoenix.models.mlp_mixer_ae", ["apex", "xformers", "vector_quantize_pytorch"]),
    ],
)
def test_importable_with_optimized_stack(module_name, required):
    """
    These modules need the `optimized` extra (vector_quantize_pytorch) plus apex/flash-attn/xformers,
    which are deliberately not part of any pip extra (see docs/installation.md for how to install
    them); skipped whenever they aren't present, which is the expected default CI environment.
    """
    for dep in required:
        pytest.importorskip(dep)
    importlib.import_module(module_name)
