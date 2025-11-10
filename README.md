
# Transformer (NumPy-only) for Stock Trend Classification

Implements the algorithm end-to-end without ML libraries (only numpy/pandas).

**Rubric sections:**
1) Tokenization & Embedding
2) Positional Encoding
3) Encoder Stack (Pre-LN)
4) Multi-Head Self-Attention
5) Normalization & Residual Connections
6) Feed-Forward NN
7) Final Encoder Output

## How to run
1. Ensure `python >= 3.8`, `numpy`, `pandas`.
2. Put `Stocks.zip` in same folder. Each CSV must include: `close_price`, `target_close`, `volume`.
3. Run: `python transformer_numpy.py`

The script trains on a toy dataset (simple) and on *all* stocks found in Stocks.zip,
saves `results.csv`, and selects the Top-5 tickers by Test accuracy (saved in `top5.txt`).
