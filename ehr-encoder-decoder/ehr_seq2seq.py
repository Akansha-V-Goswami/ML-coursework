"""LSTM encoder-decoder that predicts a patient outcome from a visit history.

Generates a synthetic electronic health record (EHR) dataset: 300 patients,
4 to 10 visits each, 6 features per visit, with padding, 20% missing values,
a nonlinear and noisy risk signal, and about 20% positive outcomes. An LSTM
encoder summarizes each patient's visit sequence and an LSTM decoder turns
that summary into a single outcome prediction.

The script prints a preview of the data, the training loss per epoch, and
test metrics, then plots the ROC curve, precision-recall curve, and
confusion matrix. No input files are needed.
"""

# ============================================
# 1. IMPORTS
# ============================================
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Dataset

# ============================================
# 2. GENERATE SYNTHETIC EHR DATA
# ============================================
np.random.seed(42)

N_PATIENTS = 300
MAX_SEQ_LEN = 10
N_FEATURES = 6
HIDDEN_DIM = 32
BATCH_SIZE = 32
EPOCHS = 20
LEARNING_RATE = 0.001

X = np.random.normal(0, 1, (N_PATIENTS, MAX_SEQ_LEN, N_FEATURES))

# Each patient has a different number of visits
lengths = np.random.randint(4, MAX_SEQ_LEN + 1, N_PATIENTS)

# Zero-pad the visits a patient did not have
for i in range(N_PATIENTS):
    X[i, lengths[i]:] = 0

# Missing data: about 20% of values set to zero
missing_mask = np.random.rand(*X.shape) < 0.2
X[missing_mask] = 0

# Later visits count more toward the outcome
time_weights = np.linspace(0.5, 1.5, MAX_SEQ_LEN)

# Nonlinear, noisy risk signal
noise = np.random.normal(0, 0.7, N_PATIENTS)

risk_signal = (
    np.tanh((X[:, :, 0] * time_weights).sum(axis=1))
    + 0.5 * (X[:, :, 1] ** 2).mean(axis=1)
    - 0.3 * X[:, :, 2].mean(axis=1)
    + noise
)

# Class imbalance: the top 20% of risk scores are positive
threshold = np.percentile(risk_signal, 80)
y = (risk_signal > threshold).astype(int)

# Readable preview: one row per visit for the first 10 patients
rows = []
for i in range(10):
    for t in range(lengths[i]):
        rows.append({
            "patient_id": i,
            "visit": t,
            "f1": X[i, t, 0],
            "f2": X[i, t, 1],
            "f3": X[i, t, 2],
            "f4": X[i, t, 3],
            "f5": X[i, t, 4],
            "f6": X[i, t, 5],
            "outcome": y[i],
        })

df_preview = pd.DataFrame(rows)
print("\n===== SAMPLE EHR DATA =====")
print(df_preview.head(20))


# ============================================
# 3. DATASET AND DATA LOADERS
# ============================================
class EHRDataset(Dataset):
    def __init__(self, X, y):
        self.X = torch.tensor(X, dtype=torch.float32)
        self.y = torch.tensor(y, dtype=torch.float32)

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]


X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

train_loader = DataLoader(EHRDataset(X_train, y_train), batch_size=BATCH_SIZE, shuffle=True)
test_loader = DataLoader(EHRDataset(X_test, y_test), batch_size=BATCH_SIZE)


# ============================================
# 4. MODEL: LSTM ENCODER-DECODER
# ============================================
class Encoder(nn.Module):
    """Reads the visit sequence and returns the final hidden and cell states."""

    def __init__(self, input_dim, hidden_dim):
        super().__init__()
        self.lstm = nn.LSTM(
            input_dim, hidden_dim,
            batch_first=True,
            dropout=0.2,
        )

    def forward(self, x):
        _, (hidden, cell) = self.lstm(x)
        return hidden, cell


class Decoder(nn.Module):
    """Takes one decoding step from the encoder state and outputs one logit."""

    def __init__(self, hidden_dim):
        super().__init__()
        self.lstm = nn.LSTM(hidden_dim, hidden_dim, batch_first=True)
        self.fc = nn.Sequential(
            nn.Linear(hidden_dim, 16),
            nn.ReLU(),
            nn.Linear(16, 1),
        )

    def forward(self, hidden, cell):
        batch_size = hidden.shape[1]
        input_step = torch.zeros(batch_size, 1, hidden.shape[2]).to(hidden.device)

        output, _ = self.lstm(input_step, (hidden, cell))
        return self.fc(output[:, -1, :])


class Seq2Seq(nn.Module):
    def __init__(self, input_dim, hidden_dim):
        super().__init__()
        self.encoder = Encoder(input_dim, hidden_dim)
        self.decoder = Decoder(hidden_dim)

    def forward(self, x):
        hidden, cell = self.encoder(x)
        return self.decoder(hidden, cell).squeeze()


# ============================================
# 5. TRAINING
# ============================================
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

model = Seq2Seq(N_FEATURES, HIDDEN_DIM).to(device)

# Weight the positive class to offset the class imbalance
pos_weight = torch.tensor([(len(y_train) - y_train.sum()) / y_train.sum()]).to(device)
criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)

optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)

for epoch in range(EPOCHS):
    model.train()
    total_loss = 0

    for xb, yb in train_loader:
        xb, yb = xb.to(device), yb.to(device)

        preds = model(xb)
        loss = criterion(preds, yb)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        total_loss += loss.item()

    print(f"Epoch {epoch + 1}: Loss = {total_loss:.4f}")

# ============================================
# 6. EVALUATION
# ============================================
model.eval()

all_probs, all_preds, all_labels = [], [], []

with torch.no_grad():
    for xb, yb in test_loader:
        xb = xb.to(device)

        logits = model(xb)
        probs = torch.sigmoid(logits).cpu().numpy()
        preds = (probs > 0.5).astype(int)

        all_probs.extend(probs)
        all_preds.extend(preds)
        all_labels.extend(yb.numpy())

auc = roc_auc_score(all_labels, all_probs)
acc = accuracy_score(all_labels, all_preds)
prec = precision_score(all_labels, all_preds)
rec = recall_score(all_labels, all_preds)
f1 = f1_score(all_labels, all_preds)

print("\n===== PERFORMANCE =====")
print(f"AUROC: {auc:.3f}")
print(f"Accuracy: {acc:.3f}")
print(f"Precision: {prec:.3f}")
print(f"Recall: {rec:.3f}")
print(f"F1 Score: {f1:.3f}")

# ============================================
# 7. ROC CURVE
# ============================================
fpr, tpr, _ = roc_curve(all_labels, all_probs)

plt.figure()
plt.plot(fpr, tpr)
plt.plot([0, 1], [0, 1], linestyle="--")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curve")
plt.show()

# ============================================
# 8. PRECISION-RECALL CURVE
# ============================================
precision, recall, _ = precision_recall_curve(all_labels, all_probs)

plt.figure()
plt.plot(recall, precision)
plt.xlabel("Recall")
plt.ylabel("Precision")
plt.title("Precision-Recall Curve")
plt.show()

# ============================================
# 9. CONFUSION MATRIX
# ============================================
cm = confusion_matrix(all_labels, all_preds)
disp = ConfusionMatrixDisplay(cm)

disp.plot()
plt.title("Confusion Matrix")
plt.show()
