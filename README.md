# Transformer from Scratch — Stock Trend Classification

A NumPy-based implementation of a Transformer encoder for stock trend classification, built from scratch without deep learning frameworks such as PyTorch or TensorFlow.

The project explores the internal mechanics of Transformer architectures, including self-attention, positional encoding, normalization, residual connections, and feed-forward networks.

**Tech Stack:** Python, NumPy, Pandas

## Transformer Architecture

The implementation covers:

1. Tokenization and Input Embeddings
2. Positional Encoding
3. Pre-Layer Normalized Encoder Stack
4. Multi-Head Self-Attention
5. Residual Connections and Layer Normalization
6. Position-Wise Feed-Forward Networks
7. Final Encoder Representations

## Training and Evaluation

The implementation runs on a toy dataset and processes stock data from `Stocks.zip`.

The script generates:

- `results.csv` — classification performance for the processed stocks.
- `top5.txt` — the five tickers with the highest test accuracy.

## How to Run

**Requirements:** Python 3.8+, NumPy, Pandas.

1. Place `Stocks.zip` in the project directory.
2. Ensure the stock CSV files contain `close_price`, `target_close`, and `volume`.
3. Run:

   `python transformer_numpy.py`
