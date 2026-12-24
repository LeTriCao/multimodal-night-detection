"""First-Order Ambisonics (FOA) 7-channel acoustic feature extraction.

Extracts 4-channel Log-Mel spectrograms plus 3-channel normalized Active Intensity
Vectors (I_x, I_y, I_z) in Mel frequency bands from 4-channel ACN/SN3D FOA audio
(24 kHz, channels ordered as [W, Y, Z, X]).

Default output shape for a 2.0-second clip (48,000 samples, n_fft=1024,
hop_length=480, n_mels=64) is [7, 100, 64] (or [B, 7, 100, 64] when batched).
"""

from __future__ import annotations

import math
import wave
from pathlib import Path
from typing import Optional, Union

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    import soundfile as sf
except ImportError:  # pragma: no cover - optional fallback
    sf = None


def _hz_to_mel(hz: torch.Tensor) -> torch.Tensor:
    return 2595.0 * torch.log10(1.0 + hz / 700.0)


def _mel_to_hz(mel: torch.Tensor) -> torch.Tensor:
    return 700.0 * (10.0 ** (mel / 2595.0) - 1.0)


def build_mel_filterbank(
    n_fft: int = 1024,
    n_mels: int = 64,
    sample_rate: int = 24000,
    f_min: float = 50.0,
    f_max: float = 12000.0,
) -> torch.Tensor:
    """Create a triangular Mel filterbank matrix of shape [n_fft // 2 + 1, n_mels]."""
    n_freqs = n_fft // 2 + 1
    f_max = min(float(f_max), sample_rate / 2.0)

    all_freqs = torch.linspace(0.0, sample_rate / 2.0, n_freqs, dtype=torch.float32)
    mel_min = _hz_to_mel(torch.tensor(float(f_min), dtype=torch.float32))
    mel_max = _hz_to_mel(torch.tensor(float(f_max), dtype=torch.float32))
    mel_points = torch.linspace(mel_min.item(), mel_max.item(), n_mels + 2, dtype=torch.float32)
    hz_points = _mel_to_hz(mel_points)

    f_diff = hz_points[1:] - hz_points[:-1]
    slopes = hz_points.unsqueeze(0) - all_freqs.unsqueeze(1)  # [n_freqs, n_mels + 2]

    down_slopes = (-slopes[:, :-2]) / (f_diff[:-1].unsqueeze(0) + 1e-8)
    up_slopes = slopes[:, 2:] / (f_diff[1:].unsqueeze(0) + 1e-8)
    fbanks = torch.clamp(torch.minimum(down_slopes, up_slopes), min=0.0)

    # Slaney-style area normalization keeps energy balanced across Mel bands.
    enorm = 2.0 / (hz_points[2 : n_mels + 2] - hz_points[:n_mels] + 1e-8)
    fbanks = fbanks * enorm.unsqueeze(0)
    return fbanks  # [n_freqs, n_mels]


def _resample_waveform(waveform: torch.Tensor, orig_sr: int, target_sr: int) -> torch.Tensor:
    """Linearly resample a [C, N] waveform when source sample rate differs from target_sr."""
    if orig_sr == target_sr or waveform.numel() == 0:
        return waveform
    target_len = max(1, int(round(waveform.shape[-1] * target_sr / orig_sr)))
    return F.interpolate(
        waveform.unsqueeze(0),
        size=target_len,
        mode="linear",
        align_corners=False,
    ).squeeze(0)


def load_foa_wav(
    wav_path: Union[str, Path],
    start_sec: float = 0.0,
    duration_sec: float = 2.0,
    target_sr: int = 24000,
    n_channels: int = 4,
) -> torch.Tensor:
    """Load a random-access slice of a 4-channel FOA WAV file as FloatTensor [4, N].

    Uses soundfile when available for fast seeking without reading the whole file,
    with a zero-dependency standard-library `wave` fallback for PCM WAV files.
    """
    wav_path = Path(wav_path)
    target_samples = int(round(duration_sec * target_sr))

    if sf is not None:
        with sf.SoundFile(str(wav_path), mode="r") as f:
            orig_sr = int(f.samplerate)
            start_frame = max(0, int(round(start_sec * orig_sr)))
            frames_to_read = int(round(duration_sec * orig_sr))
            if start_frame < len(f):
                f.seek(start_frame)
                data = f.read(frames=frames_to_read, dtype="float32", always_2d=True)
            else:
                data = np.zeros((0, f.channels), dtype=np.float32)
        waveform = torch.from_numpy(data.T.copy())  # [C, N]
    else:
        with wave.open(str(wav_path), "rb") as wf:
            orig_sr = wf.getframerate()
            file_channels = wf.getnchannels()
            sampwidth = wf.getsampwidth()
            total_frames = wf.getnframes()
            start_frame = max(0, min(total_frames, int(round(start_sec * orig_sr))))
            frames_to_read = int(round(duration_sec * orig_sr))
            wf.setpos(start_frame)
            raw = wf.readframes(frames_to_read)

        if len(raw) == 0:
            waveform = torch.zeros((file_channels, 0), dtype=torch.float32)
        elif sampwidth == 2:
            arr = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
            waveform = torch.from_numpy(arr.reshape(-1, file_channels).T.copy())
        elif sampwidth == 4:
            arr = np.frombuffer(raw, dtype=np.int32).astype(np.float32) / 2147483648.0
            waveform = torch.from_numpy(arr.reshape(-1, file_channels).T.copy())
        else:
            raise ValueError(
                f"Unsupported WAV sample width {sampwidth} bytes without soundfile installed."
            )

    if orig_sr != target_sr:
        waveform = _resample_waveform(waveform, orig_sr, target_sr)

    # Ensure exact channel count [n_channels, N]
    if waveform.shape[0] > n_channels:
        waveform = waveform[:n_channels]
    elif waveform.shape[0] < n_channels:
        pad_ch = torch.zeros((n_channels - waveform.shape[0], waveform.shape[1]), dtype=torch.float32)
        waveform = torch.cat([waveform, pad_ch], dim=0)

    # Ensure exact sample count [n_channels, target_samples]
    cur_len = waveform.shape[-1]
    if cur_len > target_samples:
        waveform = waveform[:, :target_samples]
    elif cur_len < target_samples:
        waveform = F.pad(waveform, (0, target_samples - cur_len))

    return waveform.to(torch.float32)


def add_awgn_snr(
    waveform: torch.Tensor,
    snr_db: float,
    generator: Optional[torch.Generator] = None,
) -> torch.Tensor:
    """Add Additive White Gaussian Noise to a waveform at the specified SNR (dB).

    Supports shapes [C, N] or [B, C, N].
    """
    squeeze_batch = False
    if waveform.ndim == 2:
        waveform = waveform.unsqueeze(0)
        squeeze_batch = True

    signal_power = torch.mean(waveform ** 2, dim=(-2, -1), keepdim=True).clamp(min=1e-10)
    snr_linear = 10.0 ** (float(snr_db) / 10.0)
    noise_std = torch.sqrt(signal_power / snr_linear)

    noise = torch.randn(
        waveform.shape,
        dtype=waveform.dtype,
        device=waveform.device,
        generator=generator,
    )
    noisy = waveform + noise * noise_std
    return noisy.squeeze(0) if squeeze_batch else noisy


class FOAFeatureExtractor(nn.Module):
    """Extract 7-channel FOA features (4 Log-Mel + 3 Active Intensity Vector).

    Channel order of input FOA waveform (ACN/SN3D convention used by STARSS23):
        0: W (omnidirectional)
        1: Y (sin(az) * cos(el), left-right)
        2: Z (sin(el), up-down)
        3: X (cos(az) * cos(el), front-back)

    Output tensor layout:
        channels 0..3: Normalized Log-Mel spectrograms of [W, Y, Z, X]
        channels 4..6: Unit-normalized Active Intensity Vector [I_x, I_y, I_z] in Mel bands
        shape: [7, target_frames, n_mels] (or [B, 7, target_frames, n_mels])
    """

    def __init__(
        self,
        sample_rate: int = 24000,
        n_fft: int = 1024,
        hop_length: int = 480,
        win_length: int = 1024,
        n_mels: int = 64,
        f_min: float = 50.0,
        f_max: float = 12000.0,
        target_frames: int = 100,
        eps: float = 1e-6,
        causal: bool = False,
        causal_min_std: float = 0.5,
    ) -> None:
        super().__init__()
        self.sample_rate = int(sample_rate)
        self.n_fft = int(n_fft)
        self.hop_length = int(hop_length)
        self.win_length = int(win_length)
        self.n_mels = int(n_mels)
        self.f_min = float(f_min)
        self.f_max = float(f_max)
        self.target_frames = int(target_frames)
        self.eps = float(eps)
        self.causal = bool(causal)
        self.causal_min_std = float(causal_min_std)

        self.register_buffer("window", torch.hann_window(self.win_length, dtype=torch.float32))
        self.register_buffer(
            "mel_fb",
            build_mel_filterbank(
                n_fft=self.n_fft,
                n_mels=self.n_mels,
                sample_rate=self.sample_rate,
                f_min=self.f_min,
                f_max=self.f_max,
            ),
        )

    @classmethod
    def from_config(cls, cfg: dict) -> "FOAFeatureExtractor":
        audio_cfg = cfg.get("audio", cfg)
        dataset_cfg = cfg.get("dataset", {})
        sample_rate = int(audio_cfg.get("sample_rate", 24000))
        hop_length = int(audio_cfg.get("hop_length", 480))
        clip_duration = float(dataset_cfg.get("clip_duration_sec", 2.0))
        target_frames = int(round(clip_duration * sample_rate / hop_length))
        return cls(
            sample_rate=sample_rate,
            n_fft=int(audio_cfg.get("n_fft", 1024)),
            hop_length=hop_length,
            win_length=int(audio_cfg.get("win_length", 1024)),
            n_mels=int(audio_cfg.get("n_mels", 64)),
            f_min=float(audio_cfg.get("f_min", 50.0)),
            f_max=float(audio_cfg.get("f_max", 12000.0)),
            target_frames=target_frames,
            eps=float(audio_cfg.get("eps", 1e-6)),
            causal=bool(audio_cfg.get("causal_dsp", False)),
            causal_min_std=float(audio_cfg.get("causal_min_std", 0.5)),
        )

    def _fit_frames(self, spec: torch.Tensor) -> torch.Tensor:
        """Trim or pad time dimension of [B, C, T, M] to exact `self.target_frames`."""
        cur_t = spec.shape[2]
        if cur_t == self.target_frames:
            return spec
        if cur_t > self.target_frames:
            return spec[:, :, : self.target_frames, :]
        pad_t = self.target_frames - cur_t
        return F.pad(spec, (0, 0, 0, pad_t))

    def forward(self, waveform: torch.Tensor) -> torch.Tensor:
        """Extract 7-channel features from FOA waveform `[4, N]` or `[B, 4, N]`."""
        squeeze_batch = False
        if waveform.ndim == 2:
            waveform = waveform.unsqueeze(0)
            squeeze_batch = True
        if waveform.ndim != 3 or waveform.shape[1] != 4:
            raise ValueError(
                f"Expected FOA waveform shape [4, N] or [B, 4, N], got {tuple(waveform.shape)}."
            )

        bsz, n_ch, n_samples = waveform.shape
        wav_flat = waveform.reshape(bsz * n_ch, n_samples).to(torch.float32)

        # STFT: [B*4, F, T] complex
        # When `self.causal=True`, uses left-only padding `(n_fft - hop_length, 0)` with `center=False`
        # so STFT frame `k` reads strictly samples `<= (k + 1) * hop_length - 1` (0.0 ms future lookahead).
        win = self.window.to(device=wav_flat.device, dtype=wav_flat.dtype)
        if self.causal:
            pad_left = max(0, self.n_fft - self.hop_length)
            wav_padded = F.pad(wav_flat, (pad_left, 0), mode="constant", value=0.0)
            stft_c = torch.stft(
                wav_padded,
                n_fft=self.n_fft,
                hop_length=self.hop_length,
                win_length=self.win_length,
                window=win,
                center=False,
                return_complex=True,
            )
        else:
            stft_c = torch.stft(
                wav_flat,
                n_fft=self.n_fft,
                hop_length=self.hop_length,
                win_length=self.win_length,
                window=win,
                center=True,
                pad_mode="reflect",
                return_complex=True,
            )
        n_freqs, n_frames = stft_c.shape[-2], stft_c.shape[-1]
        stft_c = stft_c.reshape(bsz, n_ch, n_freqs, n_frames).permute(0, 1, 3, 2)  # [B, 4, T, F]

        mel_fb = self.mel_fb.to(device=wav_flat.device, dtype=torch.float32)  # [F, M]

        # 1) 4-channel Log-Mel spectrogram
        power_spec = stft_c.real.pow(2) + stft_c.imag.pow(2)  # [B, 4, T, F]
        mel_spec = torch.matmul(power_spec, mel_fb)  # [B, 4, T, M]
        log_mel = torch.log(mel_spec.clamp(min=0.0) + self.eps)

        # Jointly standardize across all 4 Log-Mel channels to preserve inter-channel level cues.
        if self.causal:
            # Strictly causal cumulative running mean/std over STFT frames 0..t (0 future leakage)
            frame_mean = log_mel.mean(dim=(1, 3), keepdim=True)  # [B, 1, T, 1]
            frame_sq_mean = log_mel.pow(2).mean(dim=(1, 3), keepdim=True)  # [B, 1, T, 1]
            steps = torch.arange(1, log_mel.shape[2] + 1, device=log_mel.device, dtype=log_mel.dtype).view(
                1, 1, -1, 1
            )
            lm_mean = torch.cumsum(frame_mean, dim=2) / steps
            cum_sq = torch.cumsum(frame_sq_mean, dim=2) / steps
            min_var = max(self.causal_min_std ** 2, self.eps)
            lm_std = torch.sqrt((cum_sq - lm_mean.pow(2)).clamp(min=min_var))
        else:
            lm_mean = log_mel.mean(dim=(1, 2, 3), keepdim=True)
            lm_std = log_mel.std(dim=(1, 2, 3), keepdim=True).clamp(min=self.eps)
        log_mel_norm = (log_mel - lm_mean) / lm_std

        # 2) 3-channel Active Intensity Vector aligned with ACCDOA (x, y, z)
        # ACN/SN3D channel order: 0=W, 1=Y, 2=Z, 3=X
        w_conj = torch.conj(stft_c[:, 0])  # [B, T, F]
        i_x = torch.real(w_conj * stft_c[:, 3])  # Front-back (x = cos(el)cos(az))
        i_y = torch.real(w_conj * stft_c[:, 1])  # Left-right (y = cos(el)sin(az))
        i_z = torch.real(w_conj * stft_c[:, 2])  # Up-down    (z = sin(el))

        iv_spec = torch.stack([i_x, i_y, i_z], dim=1)  # [B, 3, T, F]
        iv_mel = torch.matmul(iv_spec, mel_fb)  # [B, 3, T, M]
        iv_norm = torch.sqrt(iv_mel.pow(2).sum(dim=1, keepdim=True) + self.eps)
        iv_unit = iv_mel / iv_norm  # [B, 3, T, M] in [-1, 1]

        features = torch.cat([log_mel_norm, iv_unit], dim=1)  # [B, 7, T, M]
        features = self._fit_frames(features)  # [B, 7, target_frames, n_mels]

        return features.squeeze(0) if squeeze_batch else features


def synthesize_directional_foa_clip(
    target_accdoa: torch.Tensor,
    sample_rate: int = 24000,
    clip_duration_sec: float = 2.0,
    generator: Optional[torch.Generator] = None,
    ambient_noise_std: float = 0.03,
) -> torch.Tensor:
    """Synthesize a physically consistent 4-channel ACN/SN3D FOA clip for dummy mode & tests.

    Given `target_accdoa` of shape [T_label, 3] (10 Hz), generates a speech-like
    harmonic signal directionalized along (x, y, z) whenever ||target|| >= 0.5.
    """
    n_samples = int(round(clip_duration_sec * sample_rate))
    t_steps = target_accdoa.shape[0]
    samples_per_step = n_samples // t_steps

    t = torch.arange(n_samples, dtype=torch.float32) / float(sample_rate)
    # Randomize pitch slightly per sample for realistic variety
    pitch_shift = 1.0
    if generator is not None:
        pitch_shift = float(0.8 + 0.5 * torch.rand(1, generator=generator).item())
    f0 = 180.0 * pitch_shift

    # Rich harmonic source (speech/footstep-like broadband harmonics + amplitude modulation)
    envelope = 0.6 + 0.4 * torch.sin(2.0 * math.pi * 4.5 * t)
    source = (
        0.50 * torch.sin(2.0 * math.pi * f0 * t)
        + 0.30 * torch.sin(2.0 * math.pi * (2.0 * f0) * t)
        + 0.20 * torch.sin(2.0 * math.pi * (3.0 * f0) * t)
        + 0.15 * torch.sin(2.0 * math.pi * (5.0 * f0) * t)
    ) * envelope

    # Upsample per-10Hz-frame direction vector (x, y, z) and activity mask to audio rate
    dir_up = target_accdoa.repeat_interleave(samples_per_step, dim=0)
    if dir_up.shape[0] < n_samples:
        dir_up = F.pad(dir_up, (0, 0, 0, n_samples - dir_up.shape[0]))
    else:
        dir_up = dir_up[:n_samples]

    activity = torch.linalg.norm(dir_up, dim=-1).clamp(0.0, 1.0)  # [N]
    sig = source * activity

    # ACN/SN3D encoding: W=1, Y=y, Z=z, X=x
    ch_w = sig
    ch_y = sig * dir_up[:, 1]
    ch_z = sig * dir_up[:, 2]
    ch_x = sig * dir_up[:, 0]

    foa = torch.stack([ch_w, ch_y, ch_z, ch_x], dim=0)
    noise = torch.randn(foa.shape, dtype=torch.float32, generator=generator) * ambient_noise_std
    return foa + noise
