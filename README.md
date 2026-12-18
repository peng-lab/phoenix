# Phoenix 🐦‍🔥

## Pan-cancer virtual spatial transcriptomics from routine histology with Phoenix

[![Tests][badge-tests]][tests]
[![Documentation][badge-docs]][documentation]
[![PyPI][badge-pypi]][pypi]

[[preprint](https://doi.org/10.64898/2026.04.25.720812)] [[weights](https://huggingface.co/peng-lab/phoenix)] [[notebook](https://github.com/peng-lab/phoenix/blob/main/phoenix_demo.ipynb)]

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://github.com/peng-lab/phoenix/blob/main/phoenix_demo.ipynb)

Phoenix is a (latent) flow matching generative model that predicts spatially resolved single-cell gene expression directly from routine H&E-stained histology images. It generalizes across cohorts, donors, organs, and tissues — enabling in silico analysis of tissue organization and treatment response at population scale.

<img src="https://raw.githubusercontent.com/peng-lab/phoenix/main/docs/_static/img/figure-1.jpg" width="800"/>

<br>

## Installation

Phoenix needs Python 3.12 or newer. It runs on CPU and on any GPU:

```bash
pip install --pre phoenix-spatial  # (or `uv add phoenix-spatial`)
```

For the optimized H100 variant (fused `apex`/`flash-attn` kernels plus `xformers`), Colab, and troubleshooting, see the
[installation guide](https://phoenix-spatial.readthedocs.io/page/installation.html).

## Usage

Phoenix predicts an expression vector for every cell in an H&E image, in five steps: download the model
files, build a SpatialData store of the slide, cut one 224x224 patch centred on each cell, load the model, and
sample. The [demo notebook](https://github.com/peng-lab/phoenix/blob/main/phoenix_demo.ipynb) runs the whole thing on a small example.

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

### 2. Build a SpatialData store

Phoenix reads cells from a [SpatialData](https://spatialdata.scverse.org) `.zarr` store built with
[spatialrefinery](https://github.com/peng-lab/spatialrefinery), which is installed with Phoenix.
spatialrefinery segments nuclei on a plain H&E slide, or converts a 10x Xenium run with its aligned H&E, into a store
holding the H&E image, the nucleus boundaries and a cell table over the gene panel.

**From an H&E slide only:**

```python
import anndata as ad
import pandas as pd
from spatialrefinery.segmentation.instanseg import segment_wsi
from spatialrefinery.segmentation.to_spatialdata import default_zarr_path, geojson_to_spatialdata

slide = "my_slide.svs"  # SVS, NDPI, OME-TIFF or another TIFF-backed format

# the store's (empty) cell table is laid out over the Phoenix gene panel
ad.AnnData(var=pd.DataFrame(index=gene_list)).write_h5ad("panel_template.h5ad")

cells = segment_wsi(slide, outdir="segmentation")  # InstanSeg nuclei; a CUDA GPU is strongly recommended
zarr_path = default_zarr_path(slide, "stores")  # -> stores/my_slide.zarr
geojson_to_spatialdata(
    geojson_path=cells,
    zarr_path=zarr_path,
    image_path=slide,
    template_adata_path="panel_template.h5ad",
)
```

**From a Xenium run** (to compare predictions with measured expression):

```python
from spatialrefinery import xenium_to_spatialdata

zarr_path = xenium_to_spatialdata(dataset_path="raw/my_xenium_run", output_path="stores")
```

See the [spatialrefinery documentation](https://spatialrefinery.readthedocs.io) for the options of both.

### 3. Load cell patches

`SpatialDataset` cuts one patch per cell, centred on it and covering 112 µm (224 px at 0.5 µm/px, i.e. 20x), reading
the H&E pixel size from the store. The normalisation constants belong to the trained model; do not change them.

```python
from torch.utils.data import DataLoader
from torchvision.transforms import InterpolationMode, v2

from phoenix.datasets.zarr_dataset import SpatialDataset

image_transform = v2.Compose(
    [
        v2.Resize((224, 224), InterpolationMode.BICUBIC),
        v2.CenterCrop((224, 224)),
        v2.ToTensor(),
        v2.Normalize((0.707223, 0.578729, 0.703617), (0.211883, 0.230117, 0.177517)),
    ]
)

dataset = SpatialDataset(
    zarr_path=zarr_path,
    table_type="table",
    gene_list=gene_list,
    patch_size=224,
    target_mpp=0.5,
    image_transform=image_transform,
)
dataloader = DataLoader(dataset, batch_size=128, shuffle=False, num_workers=0)
```

### 4. Load the model

`flow_simple` is the pure-PyTorch model and runs on CPU or any GPU. CPU works, but the ViT-Giant encoder makes it
slow for more than a few thousand cells. For the fused-kernel variant on H100s, see the
[installation guide](https://phoenix-spatial.readthedocs.io/page/installation.html).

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

### 5. Predict gene expression

```python
import anndata as ad

from phoenix.helpers.inference import FlowPipeline

# lower atol/rtol give more accurate results at the cost of more ODE solver steps
pipeline = FlowPipeline(model=flow_model, stats=statistics, atol=1e-1, rtol=1e-1)
gex_pred, coords_list = pipeline(gene_list, dataloader)  # gex_pred: (n_cells, n_genes), columns in gene_list order

adata = ad.AnnData(X=gex_pred)
adata.var_names = gene_list
# cell centres in the store's nucleus_boundaries coordinate system
adata.obsm["spatial"] = np.concatenate(coords_list)
```

### Batch inference over many slides

For many slides, the scripts in [`scripts/`](https://github.com/peng-lab/phoenix/tree/main/scripts) run steps 3–5 over a list of SpatialData `.zarr` stores and
write the prediction back into each store as `pred_table`, next to the measured table. A run is resumable: stores
that already hold a `pred_table` are skipped. The scripts are not installed by `pip`, so clone the repository to use
them.

| Script                                                                                                           | Model         | Hardware                                      |
| ---------------------------------------------------------------------------------------------------------------- | ------------- | --------------------------------------------- |
| [`run_inference.py`](https://github.com/peng-lab/phoenix/blob/main/scripts/run_inference.py)                     | `flow_simple` | CPU or any GPU                                |
| [`run_inference_flash.py`](https://github.com/peng-lab/phoenix/blob/main/scripts/run_inference_flash.py)         | `flow_llama3` | one sm_80+ GPU, with the optimized stack      |
| [`run_inference_flash_ddp.py`](https://github.com/peng-lab/phoenix/blob/main/scripts/run_inference_flash_ddp.py) | `flow_llama3` | several sm_80+ GPUs per store (Lightning DDP) |

```bash
python scripts/run_inference.py \
    --weights flow_model.pth --panel xenium_human_multi.npy --stats stats_table.npz \
    slide_a.zarr slide_b.zarr
```

All three use the same weights, panel, statistics and sampler as the steps above, with `atol=rtol=1e-1` by default.
SLURM batch scripts for each are in [`slurm_scripts/`](https://github.com/peng-lab/phoenix/tree/main/slurm_scripts).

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
[badge-docs]: https://app.readthedocs.org/projects/phoenix-spatial/badge/
[documentation]: https://phoenix-spatial.readthedocs.io
[badge-pypi]: https://img.shields.io/pypi/v/phoenix-spatial
[pypi]: https://pypi.org/project/phoenix-spatial/
[changelog]: https://phoenix-spatial.readthedocs.io/page/changelog.html
