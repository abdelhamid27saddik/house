# House Prices: Advanced Regression Techniques

Predicts house sale prices for the Kaggle competition of the same name.

## Approach
- Features: missing-value handling, ordinal quality grades, total area, bathrooms, age
- Models: Ridge, Lasso, ElasticNet and gradient boosting, blended with equal weights
- Target: `log1p(SalePrice)`
- Two outliers (living area over 4,000 sq ft, price under $300,000) are excluded from training

## Results (10-fold CV, RMSE of log price)
| Model | All rows | Excluding 2 outliers |
|---|---|---|
| Ridge | 0.1305 | 0.1106 |
| Lasso | 0.1301 | 0.1097 |
| ElasticNet | 0.1302 | 0.1098 |
| Gradient boosting | 0.1230 | 0.1097 |
| Blend | 0.1261 | 0.1074 |

## Run
Download `train.csv` and `test.csv` from Kaggle into this folder, then:

```
pip install -r requirements.txt
python house_prices.py
```
This writes `submission.csv`.
