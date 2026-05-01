from __future__ import annotations
import wave
import numpy as np
import torch


def choose_device(device: str = "auto") -> torch.device:
    if device != "auto":
        return torch.device(device)
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def write_wav(path: str, audio: torch.Tensor, sample_rate: int = 16000) -> None:
    x = audio.detach().cpu().float().squeeze(0).numpy()
    x = np.clip(x, -1.0, 1.0)
    pcm = (x * 32767.0).astype(np.int16)
    with wave.open(path, "wb") as f:
        f.setnchannels(1)
        f.setsampwidth(2)
        f.setframerate(sample_rate)
        f.writeframes(pcm.tobytes())
