# Frequency attribution for audio classifiers

[The attribution script](sobol.py) masks entire frequency bands and estimates total Sobol indices for the predicted class with the Jansen estimator. In the illustrated 220 Hz example, the lowest band ranks first at all three resolutions.

![Sensitivity of the 220 Hz class to frequency masks](https://raw.githubusercontent.com/KHOUTAIBI/KHOUTAIBI/main/assets/audio-attribution.webp)

## Run the experiment

From this directory, use Python 3.11 in a virtual environment.

```bash
python -m pip install -r requirements.txt
python sobol.py
```

The six-class CNN reached **85% accuracy on 400 synthetic validation signals** in the original practical. This replay covers one example. It uses the saved convolutional weights in `cnn.npz` and a standardised log-magnitude spectrogram with 129 frequency bins and 63 frames. Each input lasts half a second at 8 kHz.

`designs.npz` retains only the active frequency columns of 256 [Xplique](https://github.com/deel-ai/xplique) replicated Sobol samples and the corresponding hybrid blocks for 4, 8 and 12 bands. No TensorFlow installation or audio download is needed.
