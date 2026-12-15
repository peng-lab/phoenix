# Phoenix 🐦‍🔥

### Pan-cancer virtual spatial transcriptomics from routine histology with Phoenix

[![Tests][badge-tests]][tests]
[![Documentation][badge-docs]][documentation]

[[preprint](https://doi.org/10.64898/2026.04.25.720812)] [[weights](https://huggingface.co/peng-lab/phoenix)] [[notebook](https://github.com/peng-lab/phoenix/blob/main/phoenix_demo.ipynb)]

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://github.com/peng-lab/phoenix/blob/main/phoenix_demo.ipynb)

Phoenix is a (latent) flow matching generative model that predicts spatially resolved single-cell gene expression directly from routine H&E-stained histology images. It generalizes across cohorts, donors, organs, and tissues — enabling in silico analysis of tissue organization and treatment response at population scale.

<img src="https://raw.githubusercontent.com/peng-lab/phoenix/main/docs/_static/img/figure-1.jpg" width="800"/>

<br>

## Installation

Phoenix needs Python 3.12 or newer. It runs on CPU and on any GPU:

```bash
pip install "phoenix @ git+https://github.com/peng-lab/phoenix.git"  # (or `uv add`)
```

For the optimized H100 variant (fused `apex`/`flash-attn`/`xformers` kernels), Colab, and troubleshooting, see the
[installation guide](https://phoenix.readthedocs.io/page/installation.html).

## Usage

Phoenix predicts an expression vector for every cell in an H&E image, in four steps: download the model
files, cut one 224x224 patch centred on each cell, load the model, and sample. The
[demo notebook](phoenix_demo.ipynb) runs the whole thing on a small example.

### 1. Download the model files

A checkpoint comes with a gene panel (which genes, in which order) and normalisation statistics. All three must come
from the same training set.

```python
import numpy as np
from huggingface_hub import hf_hub_download

repo, trained_on = "peng-lab/phoenix", "nest"  # Nest-trained, multi-organ panel (recommended)

state_path = hf_hub_download(repo, f"weights/flow/{trained_on}/multi/cell/20x/discrete/flow_model.pth")
stats_path = hf_hub_download(repo, f"statistics/{trained_on}/multi/cell/discrete/stats_table.npz")
panel_path = hf_hub_download(repo, "panels/xenium_human_multi.npy")

gene_list = list(np.load(panel_path))
statistics = np.load(stats_path)
```

### 2. Load cell patches

Both datasets cut one patch per cell covering 112 µm (224 px at 0.5 µm/px, i.e. 20x) and pass it through the same
transform. The normalisation constants belong to the trained model; do not change them.

```python
from torch.utils.data import DataLoader
from torchvision.transforms import InterpolationMode, v2

image_transform = v2.Compose(
    [
        v2.Resize((224, 224), InterpolationMode.BICUBIC),
        v2.CenterCrop((224, 224)),
        v2.ToTensor(),
        v2.Normalize((0.707223, 0.578729, 0.703617), (0.211883, 0.230117, 0.177517)),
    ]
)
```

Pick the dataset that matches what you start from:

|                     | **H5PYDataset**                                      | **SpatialDataset**                                                                    |
| ------------------- | ---------------------------------------------------- | ------------------------------------------------------------------------------------- |
| You start from      | an H&E image only (slide, core or region)            | a SpatialData `.zarr` store, e.g. a Xenium run with registered H&E                    |
| Cells come from     | Phoenix segments nuclei (InstanSeg)                  | the store's `nucleus_boundaries`                                                      |
| Pixel size          | you pass `native_mpp`                                | read from the store                                                                   |
| The store must hold | —                                                    | `he_image`, `nucleus_boundaries`, a table with every panel gene and `obsm["spatial"]` |
| Coordinates out     | `(x, y)` in H&E pixels                               | `(x, y)` in the `nucleus_boundaries` coordinate system                                |
| Typical use         | predicting on new slides that have no molecular data | comparing predictions with measured expression                                        |

**From an H&E image (H5).** Segment once and write the patches to an HDF5 file, then read them back:

```python
from pathlib import Path

from phoenix.datasets.h5py_dataset import H5PYDataset
from phoenix.helpers.segmentor import NucleiPatchExtractor

Path("patches").mkdir(exist_ok=True)
# native_mpp is your scan's pixel size in µm/px; 0.2125 is only an example
extractor = NucleiPatchExtractor(native_mpp=0.2125, target_mpp=0.5, patch_size=224)
h5_path, n_cells = extractor.process("my_he_image.tif", out_dir="patches")

dataset = H5PYDataset(image_path=h5_path, transform=image_transform)
dataloader = DataLoader(dataset, batch_size=128, shuffle=False, num_workers=4)
```

`process` reads the full-resolution image into memory, so for a whole slide, run it on tissue regions or cores.

**From a SpatialData store (zarr):**

```python
from phoenix.datasets.zarr_dataset import SpatialDataset

dataset = SpatialDataset(
    zarr_path="demo.zarr",
    table_type="table",
    gene_list=gene_list,
    patch_size=224,
    target_mpp=0.5,
    image_transform=image_transform,
)
dataloader = DataLoader(dataset, batch_size=128, shuffle=False, num_workers=0)
```

### 3. Load the model

`flow_simple` is the pure-PyTorch model and runs on CPU or any GPU. CPU works, but the ViT-Giant encoder makes it
slow for more than a few thousand cells. For the fused-kernel variant on H100s, see the
[installation guide](https://phoenix.readthedocs.io/page/installation.html).

```python
import timm
import torch

from phoenix.models.flow_simple import FlowTransformerConfig, FlowTransformerModel

device = "cuda" if torch.cuda.is_available() else "cpu"

vision_model = timm.create_model(
    "vit_giant_patch14_reg4_dinov2",
    pretrained=False,  # the encoder weights are part of flow_model.pth
    img_size=224,
    num_classes=0,
    global_pool="token",
    init_values=1e-5,
    dynamic_img_size=False,
)
flow_model = FlowTransformerModel(
    FlowTransformerConfig(
        d_genes=1,
        d_image=1536,
        d_model=512,
        d_cross=512,
        n_heads=8,
        n_layers=8,
        qkv_bias=False,
        ffn_bias=False,
        ffn_mult=4,
        attn_drop=0.0,
        proj_drop=0.0,
        n_classes=0,
        cls_drop=0.1,
        checkpoint=False,
    ),
    vision_model=vision_model,
)
flow_model.load_state_dict(torch.load(state_path, map_location="cpu"), strict=True)
flow_model = flow_model.eval().to(device)
```

### 4. Predict gene expression

```python
import anndata as ad

from phoenix.helpers.inference import FlowPipeline

# lower atol/rtol give more accurate results at the cost of more ODE solver steps
pipeline = FlowPipeline(model=flow_model, stats=statistics, atol=1e-1, rtol=1e-1)
gex_pred, coords_list = pipeline(gene_list, dataloader)  # gex_pred: (n_cells, n_genes), columns in gene_list order

adata = ad.AnnData(X=gex_pred)
adata.var_names = gene_list
# H&E pixels for H5PYDataset, the nucleus_boundaries coordinate system for SpatialDataset
adata.obsm["spatial"] = np.concatenate(coords_list)
```

### Batch inference over many slides

For many slides, the scripts in [`scripts/`](scripts) run steps 2–4 over a list of SpatialData `.zarr` stores and
write the prediction back into each store as `pred_table`, next to the measured table. A run is resumable: stores
that already hold a `pred_table` are skipped. The scripts are not installed by `pip`, so clone the repository to use
them.

| Script                                                             | Model         | Hardware                                      |
| ------------------------------------------------------------------ | ------------- | --------------------------------------------- |
| [`run_inference.py`](scripts/run_inference.py)                     | `flow_simple` | CPU or any GPU                                |
| [`run_inference_flash.py`](scripts/run_inference_flash.py)         | `flow_llama3` | one sm_80+ GPU, with the optimized stack      |
| [`run_inference_flash_ddp.py`](scripts/run_inference_flash_ddp.py) | `flow_llama3` | several sm_80+ GPUs per store (Lightning DDP) |

```bash
python scripts/run_inference.py \
    --weights flow_model.pth --panel xenium_human_multi.npy --stats stats_table.npz \
    slide_a.zarr slide_b.zarr
```

All three use the same weights, panel, statistics and sampler as the steps above, with `atol=rtol=1e-1` by default.
SLURM batch scripts for each are in [`slurm_scripts/`](slurm_scripts).

## Release notes

See the [changelog][].

## Contact

For questions, help requests, and bug reports, please use the [issue tracker][].

## Citation

In case you found our work useful, please consider citing us:

```
@article{tran/gindra2026.04.25.720812,
	author = {Tran, Manuel and Gindra, Rushin H. and Putze, Philipp and Senbai, Kang and Palla, Giovanni and Kos, Tina and Falcomat{\`a}, Chiara and Wang, Chen and Guo, Ruifeng (Ray) and Boxberg, Melanie and Berclaz, Luc M. and Lindner, Lars H. and Bergmayr, Linda and Kn{\"o}sel, Thomas and Jurmeister, Philipp and Klauschen, Frederick and Homicsko, Krisztian and Gottardo, Raphael and Eckstein, Markus and Matek, Christian and Mock, Andreas and Theis, Fabian J. and Saur, Dieter and Peng, Tingying},
	title = {Pan-cancer virtual spatial transcriptomics from routine histology with Phoenix},
	year = {2026},
	journal = {bioRxiv},
	doi = {https://doi.org/10.64898/2026.04.25.720812},
}
```

## License

Phoenix is released under the [PolyForm Noncommercial License 1.0.0][license].

Any noncommercial purpose is permitted, including academic research, personal study, and
hobby projects. Commercial use requires a separate license — please get in touch.
See the [full license text][license] for the exact terms.

[uv]: https://github.com/astral-sh/uv
[license]: https://github.com/peng-lab/phoenix/blob/main/LICENSE
[issue tracker]: https://github.com/peng-lab/phoenix/issues
[tests]: https://github.com/peng-lab/phoenix/actions/workflows/test.yaml
[badge-tests]: https://img.shields.io/github/actions/workflow/status/peng-lab/phoenix/test.yaml?branch=main
[badge-docs]: https://app.readthedocs.org/projects/phoenix/badge/
[documentation]: https://phoenix.readthedocs.io
[changelog]: https://phoenix.readthedocs.io/page/changelog.html
