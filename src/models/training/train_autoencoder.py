import torch
import torch.nn as nn
import numpy as np

def train_model(model, X_train, X_val, epochs=30, lr=1e-3):

    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    criterion = nn.MSELoss()

    batch_size = 64

    for epoch in range(epochs):
        model.train()
        epoch_loss = 0

        for i in range(0, len(X_train), batch_size):
            batch = X_train[i:i+batch_size]

            optimizer.zero_grad()
            recon = model(batch)
            loss = criterion(recon, batch)
            loss.backward()
            optimizer.step()

            epoch_loss += loss.item()

            # if torch.isnan(batch).any():
            #     print("Batch contains NaN")

            # if torch.isnan(recon).any():
            #     print("Recon contains NaN")

            # if torch.isnan(loss):
            #     print("Loss is NaN")

        print(f"Epoch {epoch+1}/{epochs}, Loss: {epoch_loss:.4f}")

    return model


def compute_reconstruction_errors(model, X):

    # model.eval()
    # with torch.no_grad():
    #     recon = model(X_test)

    # errors = ((X_test - recon) ** 2).mean(dim=(1, 2))
    # errors = errors.numpy()

    # threshold = np.percentile(errors, 95)

    # return threshold
    model.eval()
    with torch.no_grad():
        recon = model(X)
        errors = ((X - recon) ** 2).mean(dim=(1, 2))
    return errors.cpu().numpy()

def compute_loss(model, X, batch_size=64):
    criterion = nn.MSELoss()
    model.eval()
    total = 0
    with torch.no_grad():
        for i in range(0, len(X), batch_size):
            batch = X[i:i+batch_size]
            recon = model(batch)
            total += criterion(recon, batch).item()
    return total / (len(X)//batch_size + 1)