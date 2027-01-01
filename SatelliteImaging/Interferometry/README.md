# Radar interferometry over the Grand Canyon

[The reconstruction](insar.py) registers a TerraSAR-X pair, removes orbital fringes, averages the complex interferogram and unwraps the phase on coherent terrain. The measured registration shift is **9 rows and 12 columns**. One phase cycle corresponds to 136.4 m of relative height.

![Interferometric phase and reconstructed river banks](https://raw.githubusercontent.com/KHOUTAIBI/KHOUTAIBI/main/assets/insar-canyon.webp)

## Run the experiment

From this directory, use Python 3.11 in a virtual environment.

```bash
python -m pip install -r requirements.txt
curl -fLO https://perso.telecom-paristech.fr/tupin/TPSAR/imagesinterf/TSX_GC_maitre.cxs
curl -fLO https://perso.telecom-paristech.fr/tupin/TPSAR/imagesinterf/TSX_GC_slave.cxs
python insar.py TSX_GC_maitre.cxs TSX_GC_slave.cxs
```

The reader expects the two 2048 × 2048 big-endian complex short images from the Télécom Paris exercise. The bank alignment assumes a nearly level river and is specific to this scene. `terrain.npz` contains wrapped phase, coherence and relative height. Unreliable heights remain masked. The [3D illustration](https://github.com/KHOUTAIBI/KHOUTAIBI/blob/main/assets/insar-canyon.stl) fills those gaps for display.

TerraSAR-X imagery © DLR / Airbus. The raw images are hosted by Télécom Paris and are excluded from this repository.
