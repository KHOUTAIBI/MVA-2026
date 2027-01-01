# Classification by nearest prototype

[The classifier](digits.py) learns a 32-dimensional representation of handwritten digits with a two-layer MLP. At test time it uses the nearest of ten class means in that space. The seed-zero run classified **435 of 450** test digits correctly. The animation projects the embeddings onto three axes for display.

![A digit embedding and its nearest class prototype](https://raw.githubusercontent.com/KHOUTAIBI/KHOUTAIBI/main/assets/prototypes.webp)

## Run the experiment

From this directory, use Python 3.11 in a virtual environment.

```bash
python -m pip install -r requirements.txt
python digits.py
```

The script fits the scaler, class means and principal axes on the training set. A stratified split reserves 25% of the examples for evaluation. Both the split and PyTorch use seed zero.

[Optical Recognition of Handwritten Digits](https://archive.ics.uci.edu/dataset/80/optical+recognition+of+handwritten+digits) by Ethem Alpaydin and Cenk Kaynak, via scikit-learn, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
