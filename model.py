"""
Projection-Based K-space Transformer (PKT) — Gao et al. MICCAI 2022

Adapted for fastMRI Breast:
  d_model = PROJ_LEN = 1280   (vs. 1024 in paper; our readout = 640)
  spokes  = 288               (vs. 400 in paper)
  split   = 72 in / 216 out  (vs. 100 in / 300 out in paper)
  3 independent Transformers, each predicting 72 target spokes

Training: teacher-forced decoder (target shifted right by one zero-start token).
Inference: auto-regressive generation, one spoke at a time.
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F

import config


# ── Positional encoding ───────────────────────────────────────────────────────

def _make_pe(n_spokes: int, d_model: int, spoke_offset: int) -> torch.Tensor:
    """
    Sinusoidal encoding keyed by absolute spoke index (Gao et al. Eq. 2).

    PE[is, 2j]   = sin(is / 10000^(2j / d_model))
    PE[is, 2j+1] = cos(is / 10000^(2j / d_model))

    Returns: (n_spokes, d_model)
    """
    pe = torch.zeros(n_spokes, d_model)
    pos = torch.arange(spoke_offset, spoke_offset + n_spokes, dtype=torch.float).unsqueeze(1)
    div = torch.exp(
        torch.arange(0, d_model, 2, dtype=torch.float) * (-math.log(10000.0) / d_model)
    )
    pe[:, 0::2] = torch.sin(pos * div)
    pe[:, 1::2] = torch.cos(pos * div)
    return pe  # (n_spokes, d_model)


# ── VAE bottleneck ────────────────────────────────────────────────────────────

class GlobalVAEBottleneck(nn.Module):
    """
    Global VAE bottleneck applied to encoder output.

    Mean-pools all T encoder tokens to a single vector, projects to mu and
    log_var of shape (B, latent_dim), samples z, then broadcasts the
    projection of z back as a residual to every token.

    A global latent (vs per-token) concentrates the KL into fewer dimensions,
    making posterior collapse easier to detect and regularize.

    Args:
        d_model:    encoder hidden size
        latent_dim: bottleneck size (256)
    """

    def __init__(self, d_model: int, latent_dim: int):
        super().__init__()
        self.fc_mu      = nn.Linear(d_model, latent_dim)
        self.fc_log_var = nn.Linear(d_model, latent_dim)
        self.fc_up      = nn.Linear(latent_dim, d_model)

    def forward(
        self, x: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Args:
            x: (B, T, D_MODEL) — encoder output

        Returns:
            out:     (B, T, D_MODEL) — x + broadcast residual from global latent
            mu:      (B, latent_dim)
            log_var: (B, latent_dim)
        """
        h       = x.mean(dim=1)       # (B, D_MODEL) — pool over tokens
        mu      = self.fc_mu(h)       # (B, latent_dim)
        log_var = self.fc_log_var(h)  # (B, latent_dim)

        if self.training:
            std = (0.5 * log_var).exp()
            z   = mu + std * torch.randn_like(std)
        else:
            z = mu                    # deterministic at inference

        out = x + self.fc_up(z).unsqueeze(1)  # broadcast (B, 1, D_MODEL) → (B, T, D_MODEL)
        return out, mu, log_var


# ── Single encoder-decoder Transformer ───────────────────────────────────────

class PKTTransformer(nn.Module):
    """
    Predicts one contiguous group of n_output_spokes target spokes.

    Args:
        n_output_spokes: number of spokes this transformer predicts (72)
        spoke_offset:    absolute index of the first target spoke
                         (72, 144, or 216 for the three sub-models)
    """

    def __init__(
        self,
        n_output_spokes: int,
        spoke_offset: int,
        *,
        d_model: int = config.PROJ_LEN,  # full PKTModel default (1280)
        n_layers: int = 6,
        n_heads: int = 16,
        d_ff: int = 2048,
        dropout: float = config.DROPOUT,
        vae_latent_dim: int = config.VAE_LATENT_DIM,
    ):
        super().__init__()
        self.n_output_spokes = n_output_spokes
        self.spoke_offset = spoke_offset

        # If d_model differs from PROJ_LEN, project spokes in/out of transformer space
        self.inp_proj = nn.Linear(config.PROJ_LEN, d_model) if d_model != config.PROJ_LEN else None
        self.out_proj = nn.Linear(d_model, config.PROJ_LEN) if d_model != config.PROJ_LEN else None

        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=d_ff,
            dropout=dropout,
            batch_first=True,
            norm_first=False,
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=n_layers)

        dec_layer = nn.TransformerDecoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=d_ff,
            dropout=dropout,
            batch_first=True,
            norm_first=False,
        )
        self.decoder = nn.TransformerDecoder(dec_layer, num_layers=n_layers)

        # Fixed positional encodings (not learned)
        self.register_buffer("src_pe", _make_pe(config.N_INPUT_SPOKES, d_model, 0))
        self.register_buffer("tgt_pe", _make_pe(n_output_spokes, d_model, spoke_offset))

        # VAE bottleneck between encoder output and decoder cross-attention
        self.bottleneck = GlobalVAEBottleneck(d_model, vae_latent_dim)

    def encode(
        self, src: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        src: (B, N_INPUT_SPOKES, PROJ_LEN)
        Returns (memory, mu, log_var)
        """
        if self.inp_proj is not None:
            src = self.inp_proj(src)       # (B, T, d_model)
        h = self.encoder(src + self.src_pe)
        return self.bottleneck(h)

    def decode(self, tgt: torch.Tensor, memory: torch.Tensor) -> torch.Tensor:
        """
        tgt:    (B, n_output_spokes, PROJ_LEN)  — shifted target (teacher-forced)
        memory: (B, N_INPUT_SPOKES,  d_model)
        Returns (B, n_output_spokes, PROJ_LEN)
        """
        if self.inp_proj is not None:
            tgt = self.inp_proj(tgt)       # project to d_model space
        tgt_mask = nn.Transformer.generate_square_subsequent_mask(
            tgt.shape[1], device=tgt.device
        )
        out = self.decoder(tgt + self.tgt_pe, memory, tgt_mask=tgt_mask)
        if self.out_proj is not None:
            out = self.out_proj(out)       # project back to PROJ_LEN
        return out

    def forward(
        self, src: torch.Tensor, tgt: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Teacher-forced forward pass. Returns (out, mu, log_var)."""
        memory, mu, log_var = self.encode(src)
        return self.decode(tgt, memory), mu, log_var


# ── Full PKT model (3 transformers) ──────────────────────────────────────────

class PKTModel(nn.Module):
    """
    Three independent PKTTransformers covering the 216 target spokes:
      transformer1: predicts spokes  72–143  (offset=72)
      transformer2: predicts spokes 144–215  (offset=144)
      transformer3: predicts spokes 216–287  (offset=216)

    Input/output conventions match the dataset:
      input_proj:  (B, PROJ_LEN, N_INPUT_SPOKES)  = (B, 1280, 72)
      target_proj: (B, PROJ_LEN, N_TARGET_SPOKES) = (B, 1280, 216)
    """

    def __init__(
        self,
        *,
        d_model: int = config.PROJ_LEN,  # full PKTModel default (1280)
        n_layers: int = 6,
        n_heads: int = 16,
        d_ff: int = 2048,
        dropout: float = config.DROPOUT,
        vae_latent_dim: int = config.VAE_LATENT_DIM,
    ):
        super().__init__()
        n = config.N_TARGET_SPOKES // 3
        off = config.N_INPUT_SPOKES
        self._n_out_each = n
        kwargs = dict(
            d_model=d_model, n_layers=n_layers, n_heads=n_heads,
            d_ff=d_ff, dropout=dropout, vae_latent_dim=vae_latent_dim,
        )
        self.t1 = PKTTransformer(n, spoke_offset=off,       **kwargs)
        self.t2 = PKTTransformer(n, spoke_offset=off + n,   **kwargs)
        self.t3 = PKTTransformer(n, spoke_offset=off + 2*n, **kwargs)

    # ── training forward ──────────────────────────────────────────────────────

    def forward(
        self,
        input_proj: torch.Tensor,
        target_proj: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, list[torch.Tensor], list[torch.Tensor]]:
        """
        Args:
            input_proj:  (B, 1280,  72)  — acquired projection spokes
            target_proj: (B, 1280, 216)  — ground-truth target projections
                         Pass None to run auto-regressive inference.

        Returns:
            pred:     (B, 1280, 216)
            mus:      list of 3 tensors (B, VAE_LATENT_DIM),
                      one per transformer — empty list at inference
            log_vars: same structure as mus — empty list at inference
        """
        src = input_proj.transpose(1, 2)  # (B, 72, 1280)

        if target_proj is not None:
            return self._teacher_forced(src, target_proj)
        else:
            return self._autoregressive(src)

    def _teacher_forced(
        self, src: torch.Tensor, target_proj: torch.Tensor
    ) -> tuple[torch.Tensor, list[torch.Tensor], list[torch.Tensor]]:
        """All three transformers run in parallel with teacher forcing."""
        tgt = target_proj.transpose(1, 2)  # (B, N_TARGET_SPOKES, 1280)
        n = self._n_out_each
        tgt1 = tgt[:, :n, :]
        tgt2 = tgt[:, n:2*n, :]
        tgt3 = tgt[:, 2*n:, :]

        out1, mu1, lv1 = self.t1(src, self._shift_right(tgt1))
        out2, mu2, lv2 = self.t2(src, self._shift_right(tgt2))
        out3, mu3, lv3 = self.t3(src, self._shift_right(tgt3))

        out = torch.cat([out1, out2, out3], dim=1).transpose(1, 2)  # (B, 1280, 216)
        return out, [mu1, mu2, mu3], [lv1, lv2, lv3]

    @torch.no_grad()
    def _autoregressive(
        self, src: torch.Tensor
    ) -> tuple[torch.Tensor, list, list]:
        """Generate target spokes one at a time (inference)."""
        out1 = self._ar_one(self.t1, src)
        out2 = self._ar_one(self.t2, src)
        out3 = self._ar_one(self.t3, src)
        out = torch.cat([out1, out2, out3], dim=1).transpose(1, 2)
        return out, [], []   # no mus/log_vars needed at inference

    # ── helpers ───────────────────────────────────────────────────────────────

    @staticmethod
    def _shift_right(tgt: torch.Tensor) -> torch.Tensor:
        """Prepend a zero start token and drop the last token. (B, T, D) → (B, T, D)"""
        B, T, D = tgt.shape
        start = torch.zeros(B, 1, D, device=tgt.device, dtype=tgt.dtype)
        return torch.cat([start, tgt[:, :-1, :]], dim=1)

    @staticmethod
    def _ar_one(t: PKTTransformer, src: torch.Tensor) -> torch.Tensor:
        """Auto-regressive decoding for one PKTTransformer."""
        B      = src.shape[0]
        device = src.device
        n_out  = t.n_output_spokes
        d      = t.tgt_pe.shape[-1]  # d_model (may differ from PROJ_LEN)

        memory, _, _ = t.encode(src)

        # Start token in d_model space
        decoded = torch.zeros(B, 1, d, device=device, dtype=src.dtype)

        for step in range(n_out):
            pe_slice = t.tgt_pe[:step + 1].unsqueeze(0)  # (1, step+1, d_model)
            tgt_in   = decoded + pe_slice
            tgt_mask = nn.Transformer.generate_square_subsequent_mask(
                step + 1, device=device
            )
            out      = t.decoder.forward(tgt_in, memory, tgt_mask=tgt_mask)
            next_tok = out[:, -1:, :]  # (B, 1, d_model)
            decoded  = torch.cat([decoded, next_tok], dim=1)

        result = decoded[:, 1:, :]  # (B, n_out, d_model)
        if t.out_proj is not None:
            result = t.out_proj(result)  # (B, n_out, PROJ_LEN)
        return result


# ── Lightweight PKT variant ───────────────────────────────────────────────────

class PKTModelSmall(PKTModel):
    """PKT with reduced depth and width — ~40 M params vs ~543 M for full PKT.

    d_model=512 triggers linear input/output projections in each PKTTransformer
    (PROJ_LEN=1280 → 512 on entry, 512 → 1280 on exit).
    """

    def __init__(self):
        super().__init__(
            d_model=config.D_MODEL_SMALL,
            n_layers=config.N_LAYERS_SMALL,
            n_heads=config.N_HEADS_SMALL,
            d_ff=config.D_FF_SMALL,
            vae_latent_dim=config.VAE_LATENT_DIM,
        )


# ── Conditional VAE ───────────────────────────────────────────────────────────

class CVAEModel(nn.Module):
    """
    Lightweight conditional VAE for projection completion.

    A single global latent vector z (B, LATENT) is inferred from the
    concatenation of input and target spokes (training) or sampled from
    N(0,I) (inference).  The decoder is conditioned on z and per-frequency
    input features, predicting all target spokes in one shot.

    Forward convention matches PKTModel:
        (input_proj, target_proj=None) -> (pred, [mu], [log_var])   training
        (input_proj)                   -> (pred, [],   []        )   inference
    """

    _LATENT = 256
    _HIDDEN = 512

    def __init__(self):
        super().__init__()
        Ni = config.N_INPUT_SPOKES   # 72
        No = config.N_TARGET_SPOKES  # 216
        L  = self._LATENT
        H  = self._HIDDEN

        # Encoder: per-frequency MLP → global pool → mu / log_var
        self.enc_h  = nn.Linear(Ni + No, H)
        self.enc_mu = nn.Linear(H, L)
        self.enc_lv = nn.Linear(H, L)

        # Conditioning encoder: per-frequency input features
        self.inp_enc = nn.Linear(Ni, H)

        # Decoder: broadcast z + per-frequency input features → target spokes
        self.dec = nn.Sequential(
            nn.Linear(L + H, H),
            nn.ReLU(),
            nn.Linear(H, No),
        )

    def forward(
        self,
        inp: torch.Tensor,
        tgt: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, list, list]:
        """
        inp: (B, PROJ_LEN, N_INPUT_SPOKES)
        tgt: (B, PROJ_LEN, N_TARGET_SPOKES) or None
        """
        B, P, _ = inp.shape

        # Per-frequency input encoding — shared linear across all freq bins
        inp_h = F.relu(self.inp_enc(inp))          # (B, P, H)

        if tgt is not None:
            # Encode input+target jointly per frequency, then pool globally
            h        = F.relu(self.enc_h(torch.cat([inp, tgt], dim=-1)))  # (B, P, H)
            h_global = h.mean(dim=1)               # (B, H)
            mu       = self.enc_mu(h_global)       # (B, L)
            lv       = self.enc_lv(h_global)       # (B, L)
            z        = mu + (0.5 * lv).exp() * torch.randn_like(lv)
        else:
            mu = lv = None
            z  = torch.randn(B, self._LATENT, device=inp.device, dtype=inp.dtype)

        # Broadcast z to every frequency bin and decode
        z_exp = z.unsqueeze(1).expand(B, P, -1)   # (B, P, L)
        pred  = self.dec(torch.cat([z_exp, inp_h], dim=-1))  # (B, P, No)

        if mu is not None:
            return pred, [mu], [lv]
        return pred, [], []


# ── 1-D U-Net ─────────────────────────────────────────────────────────────────

class _DoubleConv1d(nn.Module):
    """Two same-padded Conv1d + BatchNorm + ReLU (one UNet stage)."""
    def __init__(self, in_ch: int, out_ch: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(in_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm1d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv1d(out_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm1d(out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class UNet1d(nn.Module):
    """
    1-D U-Net for projection completion (Ronneberger et al. MICCAI 2015).

    Adapts the U-Net to 1-D signals:
      - PROJ_LEN = 1280 is the spatial dimension
      - N_INPUT_SPOKES = 72  are the input  channels
      - N_TARGET_SPOKES = 216 are the output channels

    Uses same-padded convolutions so skip connections concatenate directly
    without cropping. Three encoder levels give a bottleneck at PROJ_LEN/8 = 160.

    ~8 M parameters — cheapest model in the registry.
    """

    def __init__(self):
        super().__init__()
        Ni = config.N_INPUT_SPOKES   # 72
        No = config.N_TARGET_SPOKES  # 216

        # Encoder
        self.enc1  = _DoubleConv1d(Ni,  64)
        self.pool1 = nn.MaxPool1d(2)          # 1280 → 640
        self.enc2  = _DoubleConv1d(64,  128)
        self.pool2 = nn.MaxPool1d(2)          # 640  → 320
        self.enc3  = _DoubleConv1d(128, 256)
        self.pool3 = nn.MaxPool1d(2)          # 320  → 160

        # Bottleneck
        self.bottleneck = _DoubleConv1d(256, 512)

        # Decoder (up-conv + skip + double-conv)
        self.up3  = nn.ConvTranspose1d(512, 256, kernel_size=2, stride=2)  # 160 → 320
        self.dec3 = _DoubleConv1d(512, 256)   # 256 from up + 256 skip
        self.up2  = nn.ConvTranspose1d(256, 128, kernel_size=2, stride=2)  # 320 → 640
        self.dec2 = _DoubleConv1d(256, 128)   # 128 from up + 128 skip
        self.up1  = nn.ConvTranspose1d(128, 64,  kernel_size=2, stride=2)  # 640 → 1280
        self.dec1 = _DoubleConv1d(128, 64)    # 64  from up + 64  skip

        # 1×1 output head
        self.head = nn.Conv1d(64, No, kernel_size=1)

    def forward(
        self,
        inp: torch.Tensor,
        tgt: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, list, list]:
        """
        inp: (B, PROJ_LEN, N_INPUT_SPOKES)
        tgt: unused — accepted for API compatibility with PKTModel
        Returns (pred, [], [])  — no VAE, so mus/log_vars are always empty.
        """
        x = inp.transpose(1, 2)               # (B, Ni, PROJ_LEN)

        s1 = self.enc1(x)                     # (B,  64, 1280)
        s2 = self.enc2(self.pool1(s1))        # (B, 128,  640)
        s3 = self.enc3(self.pool2(s2))        # (B, 256,  320)

        b  = self.bottleneck(self.pool3(s3))  # (B, 512,  160)

        d3 = self.dec3(torch.cat([self.up3(b),  s3], dim=1))  # (B, 256, 320)
        d2 = self.dec2(torch.cat([self.up2(d3), s2], dim=1))  # (B, 128, 640)
        d1 = self.dec1(torch.cat([self.up1(d2), s1], dim=1))  # (B,  64, 1280)

        out = self.head(d1).transpose(1, 2)   # (B, PROJ_LEN, No)
        return out, [], []


# ── PatchGAN discriminator ────────────────────────────────────────────────────

class PatchDiscriminator1d(nn.Module):
    """
    1-D PatchGAN discriminator (pix2pix style).

    Receives concatenated (acquired | predicted/real) projections and outputs
    a map of patch-level real/fake logits along the PROJ_LEN dimension.
    Each output position has a receptive field of ~46 frequency bins.

    Input:  inp (B, PROJ_LEN, N_INPUT_SPOKES)
            tgt (B, PROJ_LEN, N_TARGET_SPOKES)
    Output: (B, 1, ~159) raw logits — pair with BCEWithLogitsLoss or LSGAN MSE loss.
    """

    def __init__(self):
        super().__init__()
        in_ch = config.N_INPUT_SPOKES + config.N_TARGET_SPOKES  # 288

        # PROJ_LEN path: 1280 → 640 → 320 → 160 → ~159
        # No norm on first layer (pix2pix convention).
        self.net = nn.Sequential(
            nn.Conv1d(in_ch, 64,  kernel_size=4, stride=2, padding=1, bias=True),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv1d(64,  128, kernel_size=4, stride=2, padding=1, bias=False),
            nn.InstanceNorm1d(128),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv1d(128, 256, kernel_size=4, stride=2, padding=1, bias=False),
            nn.InstanceNorm1d(256),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv1d(256,   1, kernel_size=4, stride=1, padding=1, bias=True),
        )

    def forward(self, inp: torch.Tensor, tgt: torch.Tensor) -> torch.Tensor:
        """
        inp: (B, PROJ_LEN, N_INPUT_SPOKES)
        tgt: (B, PROJ_LEN, N_TARGET_SPOKES)
        Returns: (B, 1, ~159) raw logits.
        """
        x = torch.cat([inp, tgt], dim=-1)  # (B, PROJ_LEN, 288)
        x = x.transpose(1, 2)              # (B, 288, PROJ_LEN) for Conv1d
        return self.net(x)


# ── smoke test ────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import sys

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    B = 2
    model = PKTModel().to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"Parameters: {n_params:,}  ({n_params/1e6:.1f}M)")

    # Dummy tensors matching dataset output shapes
    inp = torch.randn(B, config.PROJ_LEN, config.N_INPUT_SPOKES,  device=device)
    tgt = torch.randn(B, config.PROJ_LEN, config.N_TARGET_SPOKES, device=device)

    # ── teacher-forced training forward ──
    model.train()
    pred, mus, log_vars = model(inp, tgt)
    print(f"\nTraining forward")
    print(f"  input    : {inp.shape}   (expected [{B}, 1280, 72])")
    print(f"  target   : {tgt.shape}  (expected [{B}, 1280, 216])")
    print(f"  output   : {pred.shape}  (expected [{B}, 1280, 216])")
    assert pred.shape == (B, config.PROJ_LEN, config.N_TARGET_SPOKES), "output shape mismatch"
    assert len(mus) == 3 and len(log_vars) == 3, "expected 3 mu/log_var tensors"
    assert mus[0].shape == (B, 256), \
        f"unexpected mu shape {mus[0].shape}"
    print(f"  mu[0]    : {mus[0].shape}  (expected [{B}, 256])")
    print(f"  log_var[0]: {log_vars[0].shape}  (expected [{B}, 256])")

    # ── loss (MSE + KL) and backward ──
    mse = torch.nn.functional.mse_loss(pred, tgt)
    kl  = sum(
        -0.5 * (1 + lv - mu.pow(2) - lv.exp()).sum(-1).sum(-1).mean()
        for mu, lv in zip(mus, log_vars)
    )
    loss = mse + config.VAE_BETA * kl
    loss.backward()
    grad_norms = [p.grad.norm().item() for p in model.parameters() if p.grad is not None]
    print(f"  MSE loss : {mse.item():.6f}")
    print(f"  KL  loss : {kl.item():.6f}  (scaled: {(config.VAE_BETA * kl).item():.8f})")
    print(f"  Grad norms — min={min(grad_norms):.4f}  max={max(grad_norms):.4f}  "
          f"(none={sum(1 for p in model.parameters() if p.grad is None)})")
    assert not math.isnan(loss.item()), "NaN loss"
    assert len(grad_norms) > 0, "no gradients"

    # ── inference (auto-regressive, no target) ──
    model.eval()
    with torch.no_grad():
        pred_ar, mus_inf, log_vars_inf = model(inp[:1])  # batch=1 for speed
    print(f"\nInference (auto-regressive, batch=1)")
    print(f"  output   : {pred_ar.shape}   (expected [1, 1280, 216])")
    print(f"  mus      : {mus_inf}   (expected [])")
    assert pred_ar.shape == (1, config.PROJ_LEN, config.N_TARGET_SPOKES)
    assert mus_inf == [] and log_vars_inf == [], "inference should return empty mu/lv"
    assert not torch.isnan(pred_ar).any(), "NaN in AR output"

    print("\nAll shape and gradient checks passed.")
