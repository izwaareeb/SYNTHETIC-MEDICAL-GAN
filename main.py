# main.py
# Synthetic Medical Records with a simple GAN (as per your description)

import pandas as pd
import numpy as np

from sklearn.preprocessing import MinMaxScaler, OneHotEncoder

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

# -----------------------------
# 1) LOAD DATA
# -----------------------------
CSV_PATH = "dataset.csv"  # place this file in the same folder as main.py
df = pd.read_csv(CSV_PATH)
print("Loaded data shape:", df.shape)
print(df.head())

# -----------------------------
# 2) PREPROCESSING
#    - One-hot encode object columns
#    - Scale numeric columns to [-1, 1] for Tanh
# -----------------------------
num_cols = df.select_dtypes(include=["int64", "float64"]).columns
cat_cols = df.select_dtypes(include=["object"]).columns

# OneHotEncoder with dense output
encoder = OneHotEncoder(sparse_output=False)  # requires scikit-learn >= 1.2
cat_encoded = encoder.fit_transform(df[cat_cols]) if len(cat_cols) > 0 else np.empty((len(df), 0))

# Scale numeric columns to [-1, 1]
scaler = MinMaxScaler(feature_range=(-1, 1))
num_scaled = scaler.fit_transform(df[num_cols]) if len(num_cols) > 0 else np.empty((len(df), 0))

# Combine into a single matrix for the GAN
data_processed = np.hstack((num_scaled, cat_encoded)).astype(np.float32)
print("Processed data shape (for GAN):", data_processed.shape)

# -----------------------------
# 3) GAN ARCHITECTURE
#    - Generator (Tanh output)
#    - Discriminator (Sigmoid output)
# -----------------------------
data_dim = data_processed.shape[1]  # total features after preprocess
latent_dim = 64                     # random noise size

class Generator(nn.Module):
    def __init__(self):
        super().__init__()
        self.model = nn.Sequential(
            nn.Linear(latent_dim, 128),
            nn.LeakyReLU(0.2),
            nn.Linear(128, 256),
            nn.LeakyReLU(0.2),
            nn.Linear(256, data_dim),
            nn.Tanh()  # output in [-1, 1]
        )
    def forward(self, z):
        return self.model(z)

class Discriminator(nn.Module):
    def __init__(self):
        super().__init__()
        self.model = nn.Sequential(
            nn.Linear(data_dim, 256),
            nn.LeakyReLU(0.2),
            nn.Linear(256, 128),
            nn.LeakyReLU(0.2),
            nn.Linear(128, 1),
            nn.Sigmoid()  # probability real/fake
        )
    def forward(self, x):
        return self.model(x)

# -----------------------------
# 4) DATA LOADER
# -----------------------------
real_data = torch.tensor(data_processed, dtype=torch.float32)
dataset = TensorDataset(real_data)
loader = DataLoader(dataset, batch_size=16, shuffle=True)

# -----------------------------
# 5) TRAINING SETUP
# -----------------------------
generator = Generator()
discriminator = Discriminator()

lr = 0.0002
optim_G = torch.optim.Adam(generator.parameters(), lr=lr)
optim_D = torch.optim.Adam(discriminator.parameters(), lr=lr)

criterion = nn.BCELoss()

# -----------------------------
# 6) TRAINING LOOP
# -----------------------------
epochs = 2000
for epoch in range(epochs):
    for (real_batch,) in loader:
        batch_size = real_batch.size(0)

        # Labels
        real_labels = torch.ones((batch_size, 1))
        fake_labels = torch.zeros((batch_size, 1))

        # ---- Train Discriminator ----
        z = torch.randn(batch_size, latent_dim)
        fake_batch = generator(z)

        real_pred = discriminator(real_batch)
        fake_pred = discriminator(fake_batch.detach())

        real_loss = criterion(real_pred, real_labels)
        fake_loss = criterion(fake_pred, fake_labels)
        d_loss = (real_loss + fake_loss) / 2

        optim_D.zero_grad()
        d_loss.backward()
        optim_D.step()

        # ---- Train Generator ----
        z = torch.randn(batch_size, latent_dim)
        fake_batch = generator(z)
        # Generator wants the discriminator to think fakes are real
        g_pred = discriminator(fake_batch)
        g_loss = criterion(g_pred, real_labels)

        optim_G.zero_grad()
        g_loss.backward()
        optim_G.step()

    if epoch % 200 == 0:
        print(f"Epoch [{epoch}/{epochs}]  D_loss: {d_loss.item():.4f}  G_loss: {g_loss.item():.4f}")

# -----------------------------
# 7) GENERATE SYNTHETIC RECORDS
# -----------------------------
n_samples = 10  # generate 10 synthetic rows (as in your example)
z = torch.randn(n_samples, latent_dim)
synthetic_scaled = generator(z).detach().numpy()

# Split back into numeric + categorical parts
num_count = len(num_cols)
num_part = synthetic_scaled[:, :num_count] if num_count > 0 else np.empty((n_samples, 0))
cat_part = synthetic_scaled[:, num_count:] if cat_cols.size > 0 else np.empty((n_samples, 0))

# Inverse transforms
if num_count > 0:
    num_synthetic = scaler.inverse_transform(num_part)
    num_df = pd.DataFrame(num_synthetic, columns=num_cols)
else:
    num_df = pd.DataFrame()

if len(cat_cols) > 0:
    # OneHot inverse_transform picks the most "active" category in each group
    cat_synthetic = encoder.inverse_transform(cat_part)
    cat_df = pd.DataFrame(cat_synthetic, columns=cat_cols)
else:
    cat_df = pd.DataFrame()

# Combine into final DataFrame (numeric first, then categorical)
synthetic_df = pd.concat([num_df, cat_df], axis=1)

print("\nSynthetic samples:")
print(synthetic_df.head(n_samples))

# Save to CSV
OUTPUT_CSV = "synthetic_records.csv"
synthetic_df.to_csv(OUTPUT_CSV, index=False)
print(f"\nSaved synthetic data to: {OUTPUT_CSV}")