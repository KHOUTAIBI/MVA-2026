# Shape matching by geodesic shooting

[The shooting solver](shoot.py) integrates Hamilton’s equations for 24 pairs of fish landmarks with a Gaussian kernel of width 0.25. PyTorch differentiates through 49 Euler steps. L-BFGS reduces the sum of squared endpoint errors from **2.59 to about 0.00059**.

![A fish outline follows the deformation determined by 24 landmarks](https://raw.githubusercontent.com/KHOUTAIBI/KHOUTAIBI/main/assets/shape-geodesic.webp)

## Run the experiment

From this directory, use Python 3.11 in a virtual environment.

```bash
python -m pip install -r requirements.txt
python shoot.py
```

[The input table](landmarks.csv) contains the source and target coordinates from the MVA shape analysis practical. The solver saves the fitted initial momentum in `momentum.npy`. The [profile rendering code](https://github.com/KHOUTAIBI/KHOUTAIBI/blob/main/assets/src/fish.py) also advects a grid and a sampled outline to visualise the deformation.
