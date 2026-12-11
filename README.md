# Neural networks: motor insurance claim frequency

Does a neural network price claim frequency better than the actuarial standard, a Poisson GLM?

**Data:** freMTPL2freq (French motor third-party liability, from the CASdatasets R package, via [OpenML](https://www.openml.org/d/41214)), 678,013 policies.

## Approach

- Poisson GLM, gradient boosting and a feed-forward network with embeddings for categorical factors.
- Log-exposure enters the network as an offset.
- 60/20/20 split, keeping identical risk profiles in the same split to avoid leakage.
- The network is trained with five random seeds and the predictions averaged.
- Metric: exposure-weighted Poisson deviance (lower is better).

## Results (test set)

| Model | Poisson deviance | Deviance explained | Predicted / observed claims |
|---|---|---|---|
| Intercept only | 0.6240 | 0.0% | 1.009 |
| Poisson GLM | 0.5931 | 5.0% | 1.009 |
| Gradient boosting | **0.5729** | **8.2%** | 1.007 |
| Neural net (5-seed average) | 0.5793 | 7.2% | 0.969 |

The network beats the GLM but not gradient boosting. It also under-predicts total claims by about 3%, which would need correcting before using it for pricing. Individual seeds range from 0.5806 to 0.5820, all worse than the average of the five.

![Calibration](results/calibration.png)

## Limitations

- Network architecture was fixed, not searched.
- One train/test split.
- Frequency only; no severity model.

## Run it

```bash
pip install -r requirements.txt
python download_data.py
python analysis.py
```
