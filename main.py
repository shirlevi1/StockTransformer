import numpy as np
import pandas as pd
import zipfile
import os
import matplotlib.pyplot as plt

# ================= GLOBAL CONFIG (shared) =================
# Basic configuration used by both the small (synthetic) and big (ZIP) demos.
ZIP_PATH = "Stocks.zip"          # Path to the ZIP file with stock CSVs (used in the big demo)
SEQ_LEN = 20                     # Sequence length (number of time steps per sample)
NUM_FEATURES = 5                 # Number of features per time step in the small demo
NUM_CLASSES = 3                  # Number of target classes: decrease(0), stable(1), increase(2)
CLASS_NAMES = {0: "decrease", 1: "stable", 2: "increase"}  # For pretty printing
D_MODEL = 32                     # Model hidden size (Transformer width)
NUM_HEADS = 2                    # Number of attention heads
NUM_LAYERS = 2                   # Number of encoder layers
EPOCHS = 30                      # Training epochs for the classification head
LR = 0.01                        # Learning rate for the classification head
NOISE_STD = 0.15                 # Gaussian noise std (used for data augmentation)

# ======== Transformer primitives (from-scratch, NumPy only) ========
def positional_encoding(seq_len, d_model):
    """
    Create sinusoidal positional encodings of shape (seq_len, d_model).
    This gives the model a notion of token positions in a sequence.
    """
    pe = np.zeros((seq_len, d_model), dtype=np.float32)
    position = np.arange(seq_len)[:, None]
    div_term = np.exp(np.arange(0, d_model, 2) * (-np.log(10000.0) / d_model))
    pe[:, 0::2] = np.sin(position * div_term)
    pe[:, 1::2] = np.cos(position * div_term)
    return pe

def softmax(x):
    """
    Numerically stable softmax along the last dimension.
    Converts logits to probabilities that sum to 1.
    """
    e = np.exp(x - np.max(x, axis=-1, keepdims=True))
    return e / (e.sum(axis=-1, keepdims=True) + 1e-12)

def layer_norm(x, eps=1e-6):
    """
    Simple LayerNorm: normalize each token vector to zero mean and unit variance.
    """
    mean = x.mean(axis=-1, keepdims=True)
    var = ((x - mean) ** 2).mean(axis=-1, keepdims=True)
    return (x - mean) / np.sqrt(var + eps)

def split_heads(x, num_heads):
    """
    Reshape (B, S, D) -> (B, H, S, D/H) to perform multi-head attention.
    B: batch, S: seq len, D: model dim, H: heads.
    """
    B, S, D = x.shape
    d_h = D // num_heads
    return x.reshape(B, S, num_heads, d_h).transpose(0, 2, 1, 3)

def combine_heads(x):
    """
    Inverse of split_heads: (B, H, S, D/H) -> (B, S, D).
    """
    B, H, S, Dh = x.shape
    return x.transpose(0, 2, 1, 3).reshape(B, S, H * Dh)

def mha(x, Wq, Wk, Wv, Wo, num_heads):
    """
    Multi-Head Self-Attention (weights provided explicitly).
    x: (B, S, D). Returns: (B, S, D).
    """
    Q = x @ Wq
    K = x @ Wk
    V = x @ Wv
    Qh = split_heads(Q, num_heads)
    Kh = split_heads(K, num_heads)
    Vh = split_heads(V, num_heads)
    scores = (Qh @ Kh.transpose(0, 1, 3, 2)) / np.sqrt(Qh.shape[-1])
    A = softmax(scores)
    out = combine_heads(A @ Vh)
    out = out @ Wo
    return out

def ffn(x, W1, W2):
    """
    Position-wise feed-forward network with ReLU:
    FFN(x) = ReLU(x @ W1) @ W2
    """
    return np.maximum(0, x @ W1) @ W2

def init_encoder(d_model, num_layers):
    """
    Initialize a minimal Transformer encoder as a list of layer dicts.
    Each layer has separate weights for MHA and FFN blocks.
    """
    enc = []
    for _ in range(num_layers):
        layer = {
            'Wq': np.random.randn(d_model, d_model) * 0.1,
            'Wk': np.random.randn(d_model, d_model) * 0.1,
            'Wv': np.random.randn(d_model, d_model) * 0.1,
            'Wo': np.random.randn(d_model, d_model) * 0.1,
            'W1': np.random.randn(d_model, d_model) * 0.1,
            'W2': np.random.randn(d_model, d_model) * 0.1
        }
        enc.append(layer)
    return enc

def encoder_forward(x, encoder, num_heads):
    """
    Forward pass through all encoder layers:
    x -> MHA + residual + LN -> FFN + residual + LN.
    """
    for layer in encoder:
        mha_out = mha(x, layer['Wq'], layer['Wk'], layer['Wv'], layer['Wo'], num_heads)
        x = layer_norm(x + mha_out)
        ffn_out = ffn(x, layer['W1'], layer['W2'])
        x = layer_norm(x + ffn_out)
    return x

def one_hot(y, num_classes):
    """
    Convert integer labels (N,) to one-hot matrix (N, num_classes).
    """
    oh = np.zeros((len(y), num_classes))
    oh[np.arange(len(y)), y] = 1
    return oh

def forward_model(X, encoder, num_heads, W_out, PE):
    """
    One forward step of the classifier:
    1) Add positional encoding to X (simple projection via addition)
    2) Run the encoder
    3) Take the last token representation
    4) Linear head to logits -> softmax to probabilities
    Returns: (probs, logits, last_token)
    """
    X_proj = X + PE[np.newaxis, :, :]
    enc_out = encoder_forward(X_proj, encoder, num_heads)
    last_token = enc_out[:, -1, :]
    logits = last_token @ W_out
    probs = softmax(logits)
    return probs, logits, last_token

# =========================================================
# === PART A: Small synthetic demo ===
# =========================================================
def run_small_demo():
    """
    Build a tiny synthetic dataset with 3 classes (-1, 0, +1) + Gaussian noise,
    train only a linear head on top of a randomly initialized encoder,
    and visualize training accuracy and predictions vs. ground-truth.
    """
    print("\n================= SMALL DEMO (Synthetic) =================")
    N_SAMPLES_PER_CLASS = 30

    def create_sequence(label):
        """
        Create one synthetic sequence of length SEQ_LEN with NUM_FEATURES features.
        Base value depends on class: -1, 0, or +1; then add Gaussian noise.
        """
        base = np.zeros((SEQ_LEN, NUM_FEATURES))
        if label == 0:
            base[:] = -1.0
        elif label == 1:
            base[:] = 0.0
        else:
            base[:] = 1.0
        noise = np.random.normal(0, NOISE_STD, size=(SEQ_LEN, NUM_FEATURES))
        return base + noise

    # Build dataset: stack sequences for each class
    X_list, y_list = [], []
    for label in range(NUM_CLASSES):
        for _ in range(N_SAMPLES_PER_CLASS):
            X_list.append(create_sequence(label))
            y_list.append(label)
    X = np.array(X_list, dtype=np.float32)      # Shape: (N, SEQ_LEN, NUM_FEATURES)
    y = np.array(y_list, dtype=int)             # Shape: (N,)

    # Simple linear projection to model dimension via matrix-multiplying features
    W_proj = np.random.randn(NUM_FEATURES, D_MODEL) * 0.1
    X = X @ W_proj                              # Now each time step has size D_MODEL
    pos_enc = positional_encoding(SEQ_LEN, D_MODEL)

    # Randomly initialize the encoder (we do not backprop through it here)
    encoder = init_encoder(D_MODEL, NUM_LAYERS)

    def train(X, y, encoder, num_heads, epochs, lr):
        """
        Train only the output layer W_out using a simple gradient step
        computed from (probs - one_hot(y)). Keep encoder weights fixed.
        """
        N, S, F = X.shape
        W_out = np.random.randn(D_MODEL, NUM_CLASSES) * 0.1
        y_oh = one_hot(y, NUM_CLASSES)
        history = []
        for epoch in range(epochs):
            probs, _, last_token = forward_model(X, encoder, num_heads, W_out, pos_enc)
            dZ = probs - y_oh                     # Gradient w.r.t. logits under CE with softmax
            dW = last_token.T @ dZ / N            # Linear head gradient
            W_out -= lr * dW
            y_pred = np.argmax(probs, axis=1)
            acc = (y_pred == y).mean()
            history.append(acc)
            if epoch % 5 == 0:
                print(f"Epoch {epoch}: Accuracy = {acc*100:.2f}%")
        return W_out, history

    # Train the head and evaluate on the same synthetic set (toy example)
    W_out, history = train(X, y, encoder, NUM_HEADS, EPOCHS, LR)
    probs, _, _ = forward_model(X, encoder, NUM_HEADS, W_out, pos_enc)
    y_pred = np.argmax(probs, axis=1)
    acc = (y_pred == y).mean()
    print(f"\n[SMALL DEMO] Final Accuracy: {acc*100:.2f}%")
    if len(y_pred) > 0:
        print(f"[SMALL DEMO] Predicted class (last sample): {CLASS_NAMES[int(y_pred[-1])]}")

    # Plots: training accuracy over epochs and true vs predicted labels
    plt.figure(figsize=(12, 4))
    plt.subplot(1, 2, 1)
    plt.plot(history, marker='o')
    plt.title('Training Accuracy over Epochs (Small Demo)')
    plt.xlabel('Epoch')
    plt.ylabel('Accuracy')

    plt.subplot(1, 2, 2)
    plt.scatter(range(len(y)), y, label='True', marker='o', color='blue')
    plt.scatter(range(len(y_pred)), y_pred, label='Predicted', marker='x', color='red')
    plt.title('True vs Predicted Labels (Small Demo)')
    plt.xlabel('Sample')
    plt.ylabel('Label')
    plt.legend()
    plt.tight_layout()
    plt.show()

# ========================================================
# === PART B: ZIP-based demo  ===
# ========================================================
def run_big_demo():
    """
    Load multiple stock CSVs from a ZIP archive, engineer features,
    label each row by next-day price change, turn the time series into
    fixed-length sequences, train a linear head per stock, and plot results.
    """
    print("\n================== BIG DEMO (ZIP: Stocks.zip) ==================")
    STOCKS_TO_USE = 5
    TEST_RATIO = 0.2

    def classify_change(row):
        """
        Label by absolute next-day price change:
        > +0.01 -> increase(2), < -0.01 -> decrease(0), otherwise stable(1).
        """
        change = row['target_close'] - row['close_price']
        if change > 0.01: return 2
        elif change < -0.01: return 0
        else: return 1

    #  close_price, return_pct, sma10, rsi, vol_ratio)
    def feature_engineering(df):
        """
        Create simple technical features:
        - return_pct: daily percentage return
        - sma10: 10-day simple moving average of close
        - rsi: RSI-style momentum indicator (EWMA-based)
        - vol_ratio: volume divided by its 10-day moving average
        Also replaces inf/nan via forward/backward fill.
        """
        df = df.copy()
        df['return_pct'] = df['close_price'].pct_change().fillna(0.0)
        # SMA10
        df['sma10'] = df['close_price'].rolling(10, min_periods=1).mean()
        # RSI (Wilder-like)
        delta = df['close_price'].diff().fillna(0.0)
        gain = delta.clip(lower=0.0)
        loss = (-delta.clip(upper=0.0))
        roll_up = gain.ewm(alpha=1/14, adjust=False).mean()
        roll_dn = loss.ewm(alpha=1/14, adjust=False).mean()
        rs = roll_up / (roll_dn + 1e-12)
        df['rsi'] = 100 - 100 / (1 + rs)
        df['vol_ratio'] = df['volume'] / (df['volume'].rolling(10, min_periods=1).mean() + 1e-8)

        df = df.replace([np.inf, -np.inf], np.nan).ffill().bfill()
        return df

    def build_sequences(df, features, seq_len, augment=False, noise_std=0.0):
        """
        Turn a time-indexed table into overlapping sequences for modeling.
        Each sequence is (seq_len x len(features)); the label is the class
        at the last time step in the window. Optional Gaussian noise can be
        added for augmentation (train only).
        """
        X, y = [], []
        F = df[features].values.astype(np.float32)
        labels = df['label'].values.astype(int)
        for i in range(len(df) - seq_len):
            seq = F[i:i+seq_len, :].copy()
            if augment and noise_std > 0:
                seq += np.random.normal(0, noise_std, size=seq.shape).astype(np.float32)
            X.append(seq)
            y.append(labels[i + seq_len - 1])
        if not X:
            return np.zeros((0, seq_len, len(features)), np.float32), np.zeros((0,), dtype=int)
        return np.stack(X), np.array(y, dtype=int)

    # Read CSVs from ZIP, engineer features, split chronologically, build sequences
    X_list, y_list, stock_list = [], [], []
    if not os.path.exists(ZIP_PATH):
        raise SystemExit(f"not found  {ZIP_PATH}")
    with zipfile.ZipFile(ZIP_PATH, 'r') as zf:
        files = [f for f in zf.namelist() if f.lower().endswith('.csv')][:STOCKS_TO_USE]
        for file in files:
            df = pd.read_csv(zf.open(file))
            df['target_close'] = df['close_price'].shift(-1)
            df = df.dropna(subset=['close_price', 'target_close', 'volume']).reset_index(drop=True)
            df['label'] = df.apply(classify_change, axis=1)
            df = feature_engineering(df)
            FEATURES_BIG = ['close_price', 'return_pct', 'sma10', 'rsi', 'vol_ratio']
            split = int(len(df) * (1 - TEST_RATIO))
            df_train = df.iloc[:split].copy()
            df_test  = df.iloc[split:].copy()
            # Normalize features by train statistics only (avoid leakage)
            mu = df_train[FEATURES_BIG].mean()
            sd = df_train[FEATURES_BIG].std().replace(0, 1e-6)
            df_train[FEATURES_BIG] = (df_train[FEATURES_BIG] - mu) / sd
            df_test[FEATURES_BIG]  = (df_test[FEATURES_BIG]  - mu) / sd
            # Build sequences (optionally add noise in training windows)
            X_tr, y_tr = build_sequences(df_train, FEATURES_BIG, SEQ_LEN, augment=True, noise_std=NOISE_STD)
            X_te, y_te = build_sequences(df_test,  FEATURES_BIG, SEQ_LEN, augment=False)

            # Keep track of which stock each sequence belongs to
            stock_tr = np.array([file] * len(X_tr))
            stock_te = np.array([file] * len(X_te))
            X_list.extend([*X_tr, *X_te])
            y_list.extend([*y_tr, *y_te])
            stock_list.extend([*stock_tr, *stock_te])

    # Concatenate all sequences and labels across stocks
    X_all = np.array(X_list, dtype=np.float32)
    y_all = np.array(y_list, dtype=int)
    stock_list = np.array(stock_list)

    # Prepare encoder and positional encodings
    pos_enc = positional_encoding(SEQ_LEN, D_MODEL)
    encoder = init_encoder(D_MODEL, NUM_LAYERS)

    # Train a separate linear head per stock (encoder is shared & frozen)
    for s in np.unique(stock_list):
        idxs = np.where(stock_list == s)[0]
        N = len(idxs)
        split = int(N * (1 - TEST_RATIO))
        X_train, y_train = X_all[idxs][:split], y_all[idxs][:split]
        X_test, y_test   = X_all[idxs][split:], y_all[idxs][split:]

        # Project features to model dimension (per-stock projection)
        Fdim = X_train.shape[-1]
        W_proj = np.random.randn(Fdim, D_MODEL) * 0.1
        X_train_proj = X_train @ W_proj
        X_test_proj  = X_test  @ W_proj

        def train_model(X_tr, y_tr, encoder, num_heads, epochs, lr):
            """
            Train only W_out (linear head) on the training sequences of a single stock.
            """
            Ntr, S, F = X_tr.shape
            W_out = np.random.randn(D_MODEL, NUM_CLASSES) * 0.1
            y_oh = one_hot(y_tr, NUM_CLASSES)
            history = []
            for epoch in range(epochs):
                probs, _, last_token = forward_model(X_tr, encoder, num_heads, W_out, pos_enc)
                dZ = probs - y_oh
                dW = last_token.T @ dZ / Ntr
                W_out -= lr * dW
                y_pred = np.argmax(probs, axis=1)
                acc = (y_pred == y_tr).mean()
                history.append(acc)
            return W_out, history

        # Train head and evaluate on test split of the same stock
        W_out, history = train_model(X_train_proj, y_train, encoder, NUM_HEADS, EPOCHS, LR)

        probs, _, _ = forward_model(X_test_proj, encoder, NUM_HEADS, W_out, pos_enc)
        y_pred = np.argmax(probs, axis=1)
        acc = (y_pred == y_test).mean()

        print(f"\nStock: {os.path.splitext(os.path.basename(s))[0]}")
        print(f"Test Accuracy: {acc*100:.2f}%")
        if len(y_pred) > 0:
            print(f"Predicted class (last sample): {CLASS_NAMES[int(y_pred[-1])]}")

        # Plot training curve (train acc) and test scatter (true vs predicted)
        plt.figure(figsize=(12, 4))
        plt.plot(history, marker='o')
        plt.title(f"Training Accuracy - {os.path.splitext(os.path.basename(s))[0]}")
        plt.xlabel("Epoch")
        plt.ylabel("Accuracy")
        plt.tight_layout()
        plt.show()

        plt.figure(figsize=(12, 4))
        plt.scatter(range(len(y_test)), y_test, label='True', marker='o', color='blue')
        plt.scatter(range(len(y_pred)), y_pred, label='Predicted', marker='x', color='red')
        plt.title(f"Test True vs Predicted - {os.path.splitext(os.path.basename(s))[0]}")
        plt.xlabel("Sample")
        plt.ylabel("Label")
        plt.legend()
        plt.tight_layout()
        plt.show()

# ==============================
# Run both demos in one script
# ==============================
if __name__ == "__main__":
    # 1) Small synthetic example to explain the mechanics
    run_small_demo()
    # 2) Real data example from ZIP with simple engineered features
    run_big_demo()
