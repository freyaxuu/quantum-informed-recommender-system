"""Matched rating heads with bag, GRU, historical-gap and transition encoders."""
from __future__ import annotations

import torch
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence


class TemporalRecommender(nn.Module):
    def __init__(self, kind, n_users, n_items, mean, config):
        super().__init__()
        self.kind, self.config = kind, config
        embedding, hidden, latent = config["embedding"], config["hidden"], config["latent"]
        if hidden != latent:
            raise ValueError("Use equal hidden/latent sizes to preserve the identical rating head")
        self.register_buffer("mean", torch.tensor(mean, dtype=torch.float32))
        # Build shared modules before differing encoders to match their initial
        # weights across model kinds under a common seed.
        self.item = nn.Embedding(n_items + 1, embedding, padding_idx=0)
        self.user_bias = nn.Embedding(n_users, 1)
        self.item_bias = nn.Embedding(n_items + 1, 1, padding_idx=0)
        nn.init.zeros_(self.user_bias.weight)
        nn.init.zeros_(self.item_bias.weight)
        self.rating_head = nn.Sequential(nn.Linear(hidden + embedding, 32), nn.Tanh(), nn.Linear(32, 1))
        if kind == "bag":
            self.token_encoder = nn.Sequential(nn.Linear(embedding + 1, 48), nn.Tanh())
            self.pool_encoder = nn.Sequential(nn.Linear(48, hidden), nn.Tanh())
        else:
            self.encoder = nn.GRU(embedding + 1 + int(kind == "time"), hidden, batch_first=True)
        if kind == "dynamics":
            self.projection = nn.Sequential(nn.Linear(hidden, latent), nn.LayerNorm(latent))
            self.transition = nn.Sequential(nn.Linear(latent + embedding + 1, 32), nn.Tanh(),
                                            nn.Linear(32, latent), nn.LayerNorm(latent))

    def tokens(self, items, ratings, gaps=None):
        parts = [self.item(items), ((ratings - self.mean) / 2).unsqueeze(-1)]
        if self.kind == "time":
            parts.append(gaps.unsqueeze(-1))
        return torch.cat(parts, dim=-1)

    def predict(self, batch):
        # Target rating and target timestamp are deliberately absent here.
        tokens = self.tokens(batch["items"], batch["ratings"], batch["gaps"])
        length = batch["length"]
        if self.kind == "bag":
            valid = torch.arange(tokens.shape[1])[None, :] < length[:, None]
            pooled = (self.token_encoder(tokens) * valid.unsqueeze(-1)).sum(dim=1) / length.clamp_min(1)[:, None]
            hidden = self.pool_encoder(pooled) * (length > 0)[:, None]
        else:
            packed = pack_padded_sequence(tokens, length.clamp_min(1).cpu(), batch_first=True, enforce_sorted=False)
            _, state = self.encoder(packed)
            hidden = state[0] * (length > 0)[:, None]
        representation = self.projection(hidden) if self.kind == "dynamics" else hidden
        rating = (self.mean + self.user_bias(batch["user"]).squeeze(-1)
                  + self.item_bias(batch["target_item"]).squeeze(-1)
                  + self.rating_head(torch.cat((representation, self.item(batch["target_item"])), dim=1)).squeeze(-1))
        return rating, hidden, representation

    def auxiliary(self, batch, hidden, representation):
        """Training-only observed update; stop gradient through the whole target."""
        if self.kind != "dynamics":
            raise ValueError("Transition loss is defined only for M4")
        observed = self.tokens(batch["target_item"], batch["target"])
        with torch.no_grad():
            _, next_hidden = self.encoder(observed.detach().unsqueeze(1), hidden.detach().unsqueeze(0))
            next_representation = self.projection(next_hidden[0]).detach()
        predicted = self.transition(torch.cat((representation, observed), dim=1))
        mse = (predicted - next_representation).square().mean()
        spread = representation.std(dim=0, unbiased=False)
        variance_penalty = torch.relu(self.config["variance_floor"] - spread).square().mean()
        loss = mse + self.config["variance_weight"] * variance_penalty
        return loss, mse, variance_penalty, predicted, next_representation


def parameter_counts(model):
    total = sum(parameter.numel() for parameter in model.parameters())
    auxiliary = sum(parameter.numel() for name, parameter in model.named_parameters() if name.startswith("transition."))
    return {"parameters": total, "auxiliary_parameters": auxiliary, "inference_parameters": total - auxiliary}
