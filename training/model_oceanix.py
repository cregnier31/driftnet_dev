"""Oceanix-style fully convolutional PDF forecaster adapted to cached DriftNet patches.

This is a new, CPU-configurable implementation of the architectural ideas in
CIA-Oceanix/DriftNet (Botvynko et al., ICASSP 2023), not a checkpoint-compatible
or bit-for-bit reproduction of their published notebook.
"""
import torch
from torch import nn


class ConvLSTMCell(nn.Module):
    def __init__(self, input_channels, hidden_channels, kernel_size):
        super().__init__()
        if kernel_size % 2 != 1 or kernel_size < 1:
            raise ValueError("ConvLSTM kernel_size must be positive and odd")
        self.hidden_channels = hidden_channels
        self.gates = nn.Conv2d(input_channels + hidden_channels, 4 * hidden_channels,
                               kernel_size, padding=kernel_size // 2)

    def forward(self, x, state):
        if state is None:
            size = (x.shape[0], self.hidden_channels, *x.shape[-2:])
            h = x.new_zeros(size)
            c = x.new_zeros(size)
        else:
            h, c = state
        i, f, o, g = self.gates(torch.cat([x, h], dim=1)).chunk(4, dim=1)
        c = f.sigmoid() * c + i.sigmoid() * g.tanh()
        h = o.sigmoid() * c.tanh()
        return h, c


class OceanixDriftNet(nn.Module):
    """Nine-day PDF architecture accepting 6- or 9-day cached inputs.

    The upstream notebook uses a joint spatial CNN, a ConvLSTM and a spatial
    probability output. We preserve that pattern but correct inconsistent
    dimensions in its demonstrator and use configurable CPU-friendly widths.
    """
    def __init__(self, max_days=9, features=8, recurrent_hidden=12,
                 recurrent_kernel=3, steps_per_day=4):
        super().__init__()
        if max_days != 9 or steps_per_day != 4:
            raise ValueError("This experiment expects a nine-day/6-hour grid")
        self.max_days = max_days
        self.steps_per_day = steps_per_day
        # u, v, initial position map, wet mask, presence flag, for each day.
        self.spatial = nn.Sequential(
            nn.Conv2d(5 * max_days, features * max_days, 3,
                      padding=1, padding_mode="reflect", bias=False),
            nn.LeakyReLU(0.1),
        )
        self.recurrent = ConvLSTMCell(features, recurrent_hidden, recurrent_kernel)
        self.decoder = nn.Conv2d(recurrent_hidden * max_days,
                                 steps_per_day * max_days, 3,
                                 padding=1, padding_mode="reflect", bias=False)
        self.features = features

    def forward(self, uv, initial, mask, grid, return_pdf=False):
        if uv.ndim != 5 or uv.shape[2] != 2 or uv.shape[1] not in (6, 9):
            raise ValueError("uv must have shape (batch, 6 or 9, 2, H, W)")
        b, days, _, height, width = uv.shape
        if mask.shape != (b, height, width) or initial.shape != (b, height, width):
            raise ValueError("mask and initial must have shape (batch, H, W)")
        if grid.shape != (b, 2, height, width):
            raise ValueError("grid must have shape (batch, 2, H, W)")
        if not mask.flatten(1).any(dim=1).all():
            raise ValueError("Every sample needs at least one wet grid cell")
        initial_days = initial[:, None, None].expand(-1, days, -1, -1, -1)
        mask_days = mask[:, None, None].expand(-1, days, -1, -1, -1).to(uv.dtype)
        present = torch.ones_like(initial_days)
        data = torch.cat((uv, initial_days, mask_days, present), dim=2)
        if days < self.max_days:
            extra = data.new_zeros((b, self.max_days - days, 5, height, width))
            data = torch.cat((data, extra), dim=1)
        encoded = self.spatial(data.reshape(b, 5 * self.max_days, height, width))
        encoded = encoded.reshape(b, self.max_days, self.features, height, width)
        states = None
        outputs = []
        for day in range(self.max_days):
            states = self.recurrent(encoded[:, day], states)
            outputs.append(states[0])
        logits = self.decoder(torch.cat(outputs, dim=1))
        logits = logits[:, :days * self.steps_per_day]
        # Spatial normalization produces a PDF at each 6-hour forecast step.
        logits = logits.masked_fill(~mask[:, None].bool(), torch.finfo(logits.dtype).min)
        pdf = logits.flatten(2).softmax(dim=-1)
        prediction = torch.einsum("bts,bcs->btc", pdf, grid.flatten(2))
        if return_pdf:
            return prediction, pdf.reshape(b, days * self.steps_per_day, height, width)
        return prediction
