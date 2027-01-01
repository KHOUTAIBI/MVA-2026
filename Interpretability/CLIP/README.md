# Inside the CLIP vision transformer

[The layer probe](layers.py) records the attention output of each block in OpenCLIP ViT-B/32. After removing the class token, it fits three principal components to each layer’s 49 patch vectors. For COCO validation image 39769, the three components retain **33% to 89%** of patch variance.

![Patch features over twelve attention blocks](https://raw.githubusercontent.com/KHOUTAIBI/KHOUTAIBI/main/assets/clip-layers.webp)

## Run the experiment

From this directory, use Python 3.11 in a virtual environment.

```bash
python -m pip install -r requirements.txt
python layers.py photo.jpg
```

Supply any photograph. The first run downloads the LAION-2B weights. Pass `--weights path/to/open_clip_model.safetensors` to use a local checkpoint. The output `layers.npz` contains the unscaled 7 × 7 maps and the variance fraction for each layer. The [profile renderer](https://github.com/KHOUTAIBI/KHOUTAIBI/blob/main/assets/src/clip_layers.py) uses maps with component order and signs aligned across layers.

The reference photo is [Cats and remote controllers](https://www.flickr.com/photo.gne?id=210383891) by DocChewbacca, from COCO val2017. The cropped and overlaid figure is shared under [CC BY-SA 2.0](https://creativecommons.org/licenses/by-sa/2.0/).
