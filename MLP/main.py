import torch
import torch.nn as nn
import torch.optim as optim

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)

from model import MLPSequential

# =====================================================
# CREATION DOSSIER SAUVEGARDE
# =====================================================

os.makedirs("saved_models", exist_ok=True)

# =====================================================
# CHARGEMENT DATASET
# =====================================================

df = pd.read_csv("archive/data.csv")

print("\n===== DATASET =====")
print(df.shape)

print("\n===== INFO =====")
print(df.info())

print("\n===== NULL VALUES =====")
print(df.isnull().sum())

print("\n===== HEAD =====")
print(df.head())

# =====================================================
# PREPARATION DATASET
# =====================================================

# supprimer colonnes inutiles
df = df.drop(columns=["id", "Unnamed: 32"])

# convertir diagnostic :
# M = malignant = 1
# B = benign = 0

df["diagnosis"] = df["diagnosis"].map({
    "M": 1,
    "B": 0
})

# features
X = df.drop("diagnosis", axis=1)

# target
y = df["diagnosis"]

# =====================================================
# DEVICE CPU / GPU
# =====================================================

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("\nDevice utilisé :", device)

# =====================================================
# NORMALISATION
# =====================================================

scaler = StandardScaler()

X = scaler.fit_transform(X)

# =====================================================
# TRAIN / VALIDATION / TEST SPLIT
# =====================================================

# train + temp
X_train, X_temp, y_train, y_temp = train_test_split(
    X,
    y,
    test_size=0.3,
    random_state=42
)

# validation + test
X_val, X_test, y_val, y_test = train_test_split(
    X_temp,
    y_temp,
    test_size=0.5,
    random_state=42
)

# =====================================================
# CONVERSION EN TENSEURS
# =====================================================

X_train = torch.tensor(
    X_train,
    dtype=torch.float32
).to(device)

X_val = torch.tensor(
    X_val,
    dtype=torch.float32
).to(device)

X_test = torch.tensor(
    X_test,
    dtype=torch.float32
).to(device)

y_train = torch.tensor(
    y_train.values,
    dtype=torch.float32
).view(-1, 1).to(device)

y_val = torch.tensor(
    y_val.values,
    dtype=torch.float32
).view(-1, 1).to(device)

y_test = torch.tensor(
    y_test.values,
    dtype=torch.float32
).view(-1, 1).to(device)

# =====================================================
# INITIALISATION XAVIER
# =====================================================

def init_weights_xavier(m):

    if isinstance(m, nn.Linear):

        nn.init.xavier_uniform_(m.weight)

        nn.init.zeros_(m.bias)

        # =====================================================
# INITIALISATION GAUSSIENNE
# =====================================================

def init_weights_gaussian(m):

    if isinstance(m, nn.Linear):

        nn.init.normal_(
            m.weight,
            mean=0,
            std=0.01
        )

        nn.init.zeros_(m.bias)

# =====================================================
# INITIALISATION CONSTANTE
# =====================================================

def init_weights_constant(m):

    if isinstance(m, nn.Linear):

        nn.init.constant_(
            m.weight,
            0.5
        )

        nn.init.zeros_(m.bias)

# =====================================================
# MODELE
# =====================================================

input_size = X.shape[1]

model = MLPSequential(input_size).to(device)

# appliquer initialisation
model.apply(init_weights_xavier)

print("\n===== MODELE =====")
print(model)

# =====================================================
# NAMED PARAMETERS
# =====================================================

print("\n===== NAMED PARAMETERS =====")

for name, param in model.named_parameters():

    print(name, param.shape)

# =====================================================
# STATE DICT
# =====================================================

print("\n===== STATE DICT =====")

for key in model.state_dict():

    print(key)

# =====================================================
# LOSS + OPTIMIZER
# =====================================================

criterion = nn.BCELoss()

optimizer = optim.Adam(
    model.parameters(),
    lr=0.001
)

# =====================================================
# ENTRAINEMENT
# =====================================================

epochs = 100

train_losses = []

val_losses = []

for epoch in range(epochs):

    model.train()

    # =========================
    # FORWARD
    # =========================

    outputs = model(X_train)

    loss = criterion(outputs, y_train)

    # =========================
    # BACKPROPAGATION
    # =========================

    optimizer.zero_grad()

    loss.backward()

    optimizer.step()

    train_losses.append(loss.item())

    # =========================
    # VALIDATION
    # =========================

    model.eval()

    with torch.no_grad():

        val_outputs = model(X_val)

        val_loss = criterion(
            val_outputs,
            y_val
        )

    val_losses.append(val_loss.item())

    # =========================
    # AFFICHAGE
    # =========================

    if (epoch + 1) % 10 == 0:

        print(
            f"Epoch [{epoch+1}/{epochs}] "
            f"Train Loss: {loss.item():.4f} "
            f"Val Loss: {val_loss.item():.4f}"
        )

# =====================================================
# EVALUATION
# =====================================================

model.eval()

with torch.no_grad():

    predictions = model(X_test)

    predicted = (predictions > 0.5).float()

# =====================================================
# METRIQUES
# =====================================================

accuracy = accuracy_score(
    y_test.cpu(),
    predicted.cpu()
)

precision = precision_score(
    y_test.cpu(),
    predicted.cpu()
)

recall = recall_score(
    y_test.cpu(),
    predicted.cpu()
)

f1 = f1_score(
    y_test.cpu(),
    predicted.cpu()
)

print("\n===== RESULTATS =====")

print(f"Accuracy  : {accuracy:.4f}")

print(f"Precision : {precision:.4f}")

print(f"Recall    : {recall:.4f}")

print(f"F1-score  : {f1:.4f}")

# =====================================================
# MATRICE DE CONFUSION
# =====================================================

cm = confusion_matrix(
    y_test.cpu(),
    predicted.cpu()
)

plt.figure(figsize=(6, 5))

sns.heatmap(
    cm,
    annot=True,
    fmt='d',
    cmap='Blues'
)

plt.title("Confusion Matrix")

plt.xlabel("Predicted")

plt.ylabel("Real")

plt.show()

# =====================================================
# COURBE LOSS
# =====================================================

plt.figure(figsize=(8, 5))

plt.plot(
    train_losses,
    label="Train Loss"
)

plt.plot(
    val_losses,
    label="Validation Loss"
)

plt.legend()

plt.title("Training & Validation Loss")

plt.xlabel("Epoch")

plt.ylabel("Loss")

plt.show()

# =====================================================
# SAUVEGARDE MODELE
# =====================================================

torch.save(
    model.state_dict(),
    "saved_models/mlp_model.pth"
)

print("\nModele sauvegarde !")

# =====================================================
# RECHARGEMENT MODELE
# =====================================================

loaded_model = MLPSequential(input_size).to(device)

loaded_model.load_state_dict(
    torch.load("saved_models/mlp_model.pth")
)

loaded_model.eval()

print("\nModele recharge avec succes !")