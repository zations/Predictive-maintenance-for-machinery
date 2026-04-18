import torch
import torch.nn as nn


class LSTMAutoencoder(nn.Module):
    def __init__(self, n_features, hidden_size=64, latent_size=32):
        super(LSTMAutoencoder, self).__init__()

        self.encoder_lstm = nn.LSTM(
            input_size=n_features,
            hidden_size=hidden_size,
            batch_first=True
        )

        self.encoder_fc = nn.Linear(hidden_size, latent_size)

        self.decoder_fc = nn.Linear(latent_size, hidden_size)

        self.decoder_lstm = nn.LSTM(
            input_size=hidden_size,
            hidden_size=n_features,
            batch_first=True
        )

    def forward(self, x):
        # x: (batch, time, features)

        _, (h, _) = self.encoder_lstm(x)
        latent = self.encoder_fc(h[-1])

        decoder_input = self.decoder_fc(latent)
        decoder_input = decoder_input.unsqueeze(1).repeat(1, x.size(1), 1)

        reconstructed, _ = self.decoder_lstm(decoder_input)

        return reconstructed
