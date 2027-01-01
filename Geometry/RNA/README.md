# Segmentation of RNA surfaces

[PointNet](pointnet.py) assigns one of 260 labels to each vertex. The model classified **130,158 of 193,387 vertices** correctly across 13 test meshes (67.30%). The animation shows the best individual mesh, 4LT8_RB, with 83.92% accuracy.

![Reference and predicted nucleotide labels on surface 4LT8_RB](https://raw.githubusercontent.com/KHOUTAIBI/KHOUTAIBI/main/assets/rna-segmentation.webp)

## Run the experiment

From this directory, use Python 3.11 in a virtual environment.

```bash
python -m pip install -r requirements.txt
python evaluate.py /path/to/RNADataset /path/to/model_latest.pth
```

[Evaluation](evaluate.py) reads the course dataset’s `test.txt`, `off/` and `labels/` folders and a segmentation checkpoint. These inputs are external. The [per-mesh counts](test_counts.csv) let you check the reported accuracy without the checkpoint. Divide the sum of correct predictions by the sum of vertex counts.

The mesh data come from Adrien Poulenard, Marie-Julie Rakotosaona, Yann Ponty and Maks Ovsjanikov (2019). See the [dataset licence](LICENSE).
