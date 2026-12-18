# Installation

Phoenix needs Python 3.12 or newer. We recommend installing it into a fresh virtual environment, managed with
[uv](https://github.com/astral-sh/uv) or `venv`.

| You want to                                                         | Install                                                  |
| ------------------------------------------------------------------- | -------------------------------------------------------- |
| Predict gene expression on CPU or any GPU, segment, run the scripts | [Standard install](#standard-install)                    |
| Run the fused-kernel model variant on H100s                         | [Optimized variant](#optimized-variant-for-h100-cuda-13) |
| Contribute to Phoenix                                               | [Contributing guide](contributing.md)                    |

## Standard install

```bash
pip install --pre phoenix-spatial   # or: uv add phoenix-spatial
```

The distribution is called `phoenix-spatial` on PyPI; the import name stays `phoenix`. pip needs `--pre` while
Phoenix, and its `spatialrefinery` dependency, only have pre-releases. uv needs no flag: it takes a pre-release when a
package has nothing else. Don't pass `--prerelease=allow` to uv: it also pulls in pre-releases of unrelated
dependencies, such as a numpy release candidate that `instanseg`'s `fastremap` dependency fails to import with. For the latest development version, install from
GitHub instead: `pip install "phoenix-spatial @ git+https://github.com/peng-lab/phoenix.git"`.

This installs everything Phoenix uses (PyTorch, timm, h5py, SpatialData, Lightning, nuclei segmentation). It does not
pin PyTorch, so an existing installation is reused. For a GPU, install the CUDA build of PyTorch you want _first_,
using the [PyTorch selector](https://pytorch.org/get-started/locally/). On Google Colab, run the same command: the
preinstalled PyTorch is kept.

Check that the model builds and runs one forward pass on CPU:

```bash
python -c "
import torch
from phoenix.models.flow_simple import FlowTransformerConfig, FlowTransformerModel

model = FlowTransformerModel(FlowTransformerConfig(d_genes=1, d_image=1536, d_model=512, d_cross=512, n_heads=8, n_layers=8))
out = model(torch.rand(1, 377, 1), torch.rand(1), torch.rand(1, 256, 1536))
print(out.shape)  # torch.Size([1, 377, 1])
"
```

## Optimized variant for H100 (CUDA 13)

`phoenix.models.flow_llama3` and `phoenix.models.mlp_mixer_ae` reimplement the flow transformer and the latent
autoencoder with the fused kernels from `apex` and `flash-attn`, and the SwiGLU layer from `xformers`. **You only
need this for speed.**
`phoenix.models.flow_simple` from the standard install loads the same weights.

Requirements:

- Linux x86_64 and Python 3.12–3.14.
- A CUDA 13.0 toolkit (`nvcc`), to build `apex`.
- A GPU of compute capability sm_80 or newer (A100/H100/H200). The `flash-attn` wheels have no kernels for older GPUs.

Run all steps from a clone of the repository:

```bash
git clone https://github.com/peng-lab/phoenix.git && cd phoenix

# 1. phoenix + torch==2.12.1 / torchvision==0.27.1, the versions the flash-attn wheel below is built for
uv sync --extra optimized

# 2. flash-attn (prebuilt wheel)
uv pip install --index https://wheels.astral.sh/simple/cu130/ \
    "flash-attn==2.8.3.post1+cu.13.0.torch.2.12"
uv pip install ninja

# 3. apex (no wheel index; build against the installed torch)
git clone https://github.com/NVIDIA/apex.git
(cd apex && TORCH_CUDA_ARCH_LIST="9.0" APEX_CPP_EXT=1 APEX_CUDA_EXT=1 \
    uv build --wheel --no-build-isolation -o ../wheels .)

uv pip install wheels/apex-*.whl

# 4. xformers (pure Python) + mslk, the kernel package it depends on, built for torch 2.12
uv pip install --index https://download.pytorch.org/whl/cu130 "xformers==0.0.36" "mslk==1.2.0"
```

`TORCH_CUDA_ARCH_LIST` must match the compute capability of the GPU you will run on: `9.0` for H100, `"8.0;9.0"` for
A100 and H100. If you leave it unset, torch builds only for the GPU of the machine that runs the build.

Verify the install on the target GPU:

```bash
python -c "
import torch
from apex.normalization import FusedRMSNorm
from flash_attn import flash_attn_func
from xformers.ops import SwiGLU
print(torch.__version__, torch.version.cuda, torch.cuda.get_device_capability())
"
```

> [!WARNING]
> `uv sync` removes packages that `pyproject.toml` does not declare. After steps 2–4, every later sync must add
> `--inexact` (`uv sync --extra optimized --inexact`). Without it, `flash-attn`, `apex` and `xformers` are silently
> uninstalled.

**On a SLURM cluster:** compute nodes often have no internet. Run the `git clone` and `uv pip install` steps on a login
node, and the apex `uv build` step as a batch job. `nvcc` cross-compiles for `TORCH_CUDA_ARCH_LIST`, so the build node
needs the CUDA 13 toolkit but not the target GPU.

## Troubleshooting

- **`no kernel image is available for execution on the device`**: `apex` or `flash-attn` was built for a different GPU.
  Rebuild with the right `TORCH_CUDA_ARCH_LIST`, or use `flow_simple`.
- **`xformers` warns that `mslk` could not be imported or loaded:** `mslk` must match your torch version
  (see its [compatibility table](https://github.com/meta-pytorch/MSLK#release-compatibility-table): `1.2.0` for torch
  2.12). The `mslk` on PyPI is an empty placeholder, so a plain `pip install xformers` does not give you a working one.
  Install both from the PyTorch index as in step 4.
- **`SwiGLU` is not fused:** since 0.0.36, `xformers` is pure Python and its fused SwiGLU kernel is not part of the
  open-source release, so `SwiGLU` always runs as plain PyTorch ops. This is expected; building `xformers` from source
  does not change it.
- **`flash_attn`, `apex` or `xformers` disappeared:** a `uv sync` without `--inexact` removed them. Reinstall `apex`
  from `wheels/`, and rerun steps 2 and 4.
