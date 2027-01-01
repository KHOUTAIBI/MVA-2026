# Stereo reconstruction from satellite images

[The stereo matcher](stereo.py) combines a 5 × 5 census cost with four scan directions, subpixel interpolation and a left-right check. For the Buenos Aires pair, **95.3%** of pixels passed consistency and speckle filtering in this implementation.

![A WorldView-3 image and relative building heights in Buenos Aires](https://raw.githubusercontent.com/KHOUTAIBI/KHOUTAIBI/main/assets/stereo-city.webp)

## Run the experiment

From this directory, use Python 3.11 in a virtual environment.

```bash
python -m pip install -r requirements.txt
python stereo.py pair.npz --pixels-per-metre -0.5065
```

The input is a rectified stereo pair stored with `numpy.savez("pair.npz", r1=left, r2=right, d=[-17, 10])`. The two arrays are equally sized grayscale views. The signed disparity slope is specific to this pair’s camera models. Change it for a different scene. The script starts after rectification and saves disparity and relative height in `stereo_result.npz`. Missing values remain NaN. The [3D illustration](https://github.com/KHOUTAIBI/KHOUTAIBI/blob/main/assets/stereo-city.stl) fills gaps and smooths heights.

The original crop was centred on 58.5837985° W, 34.489969° S, using the WorldView-3 acquisitions of 18 December 2015 at 14:04:55 and 14:05:10. IARPA Multi-View Stereo 3D Mapping Challenge, imagery courtesy of DigitalGlobe. The source pair is external. This implementation follows the MVA satellite imaging practical and the matching methods in Gabriele Facciolo’s course utilities.
