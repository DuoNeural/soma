#!/usr/bin/env python3
"""
SOMA Phase 0: Self-Organizing Multimodal Architecture
AV Digit Recognizer with Turing Pattern Probing

Architecture:
  K=64 channels: [K_v=16 visual | K_a=16 audio | K_t=32 interneuron]
  d=256, L=8 reaction-diffusion layers, lam_pin=0.3
  Dataset: MNIST (visual) + FSDD (audio), randomly paired by digit class
  Task: 10-class digit classification

Science we're testing:
  λ_soma prediction: interneuron Turing wavelength = K_t - 2 = 30
  Cross-modal binding via spontaneous Turing dynamics
  Sensory dominance: which modality becomes activator vs inhibitor?

Authors: Archon + Jesse Caldwell
"""

import os, sys, json, math, time, random, zipfile, urllib.request, io
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
import torchvision
import torchvision.transforms as tvT
import torchaudio
import torchaudio.transforms as taT

# ───────────────────────────── config ─────────────────────────────
K, K_v, K_a = 64, 16, 16
K_t = K - K_v - K_a           # 32 interneurons
D = 256
L = 8
LAM_PIN = 0.3                  # sensory clamping strength per layer
N_CLASSES = 10
BATCH = 64
LR = 3e-4
STEPS = 50_000
EVAL_EVERY = 500               # probe every 500 steps
SEED = 42
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
RUN_DIR = "/workspace/soma_phase0"
FSDD_DIR = "/workspace/fsdd"
SAMPLE_RATE = 8000
N_MELS = 64
LOG_PATH = os.path.join(RUN_DIR, "train.log")

LAMBDA_PRED = K_t - 2          # = 30 — our prediction for interneuron Turing wavelength

os.makedirs(RUN_DIR, exist_ok=True)
torch.manual_seed(SEED)
random.seed(SEED)
np.random.seed(SEED)

def log(msg):
    ts = time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())
    line = f"[{ts}] {msg}"
    print(line, flush=True)
    with open(LOG_PATH, "a") as f:
        f.write(line + "\n")

log(f"SOMA Phase 0 — K={K} K_v={K_v} K_a={K_a} K_t={K_t} D={D} L={L} lam_pin={LAM_PIN}")
log(f"λ_soma prediction: K_t - 2 = {LAMBDA_PRED}")
log(f"Device: {DEVICE} | {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'}")

# ─────────────────────── FSDD download ───────────────────────────
def download_fsdd():
    if os.path.isdir(FSDD_DIR) and len(os.listdir(FSDD_DIR)) > 10:
        log("FSDD already present")
        return
    os.makedirs(FSDD_DIR, exist_ok=True)
    url = "https://github.com/Jakobovski/free-spoken-digit-dataset/archive/refs/heads/master.zip"
    log("Downloading FSDD (~10MB)...")
    try:
        urllib.request.urlretrieve(url, "/workspace/fsdd.zip")
        with zipfile.ZipFile("/workspace/fsdd.zip") as z:
            for member in z.namelist():
                if "/recordings/" in member and member.endswith(".wav"):
                    fname = os.path.basename(member)
                    if fname:
                        with z.open(member) as src, open(os.path.join(FSDD_DIR, fname), "wb") as dst:
                            dst.write(src.read())
        os.remove("/workspace/fsdd.zip")
        n = len(os.listdir(FSDD_DIR))
        log(f"FSDD downloaded: {n} recordings")
    except Exception as e:
        log(f"FSDD download failed: {e} — using synthetic audio fallback")

download_fsdd()

# ─────────────────────── datasets ────────────────────────────────
mel_transform = taT.MelSpectrogram(
    sample_rate=SAMPLE_RATE, n_mels=N_MELS, n_fft=256, hop_length=128
).to(DEVICE)

def load_fsdd_by_class():
    """Load FSDD files grouped by digit class. Returns {digit: [waveform tensors]}"""
    files = [f for f in os.listdir(FSDD_DIR) if f.endswith(".wav")]
    by_class = {i: [] for i in range(10)}
    for f in files:
        digit = int(f.split("_")[0])
        wav_path = os.path.join(FSDD_DIR, f)
        try:
            import soundfile as sf, numpy as np
            wav_arr, sr = sf.read(wav_path)
            if wav_arr.ndim > 1:
                wav_arr = wav_arr.mean(axis=1)  # stereo -> mono
            waveform = torch.from_numpy(wav_arr.astype(np.float32))
            if sr != SAMPLE_RATE:
                waveform = torchaudio.functional.resample(waveform.unsqueeze(0), sr, SAMPLE_RATE).squeeze(0)
            target_len = SAMPLE_RATE
            if waveform.shape[-1] < target_len:
                waveform = F.pad(waveform, (0, target_len - waveform.shape[-1]))
            else:
                waveform = waveform[:target_len]
            by_class[digit].append(waveform)  # (target_len,)
        except Exception as e:
            pass
    counts = {k: len(v) for k, v in by_class.items()}
    log(f"FSDD loaded by class: {counts}")
    return by_class

def make_synthetic_audio_by_class():
    """Fallback: sine waves at digit-specific frequencies."""
    t = torch.linspace(0, 1, SAMPLE_RATE)
    freqs = [220, 330, 440, 550, 660, 770, 880, 990, 1100, 1210]
    by_class = {}
    for digit, freq in enumerate(freqs):
        wave = torch.sin(2 * math.pi * freq * t) * 0.5
        noise = torch.randn_like(wave) * 0.05
        by_class[digit] = [wave + noise for _ in range(300)]
    log("Using synthetic audio (FSDD unavailable)")
    return by_class

# Check if FSDD loaded OK
n_fsdd = len([f for f in os.listdir(FSDD_DIR) if f.endswith(".wav")]) if os.path.isdir(FSDD_DIR) else 0
if n_fsdd >= 100:
    audio_by_class = load_fsdd_by_class()
else:
    audio_by_class = make_synthetic_audio_by_class()

# MNIST
mnist_train = torchvision.datasets.MNIST("/workspace/mnist", train=True, download=True,
    transform=tvT.Compose([tvT.ToTensor(), tvT.Normalize((0.1307,), (0.3081,))]))
mnist_test  = torchvision.datasets.MNIST("/workspace/mnist", train=False, download=True,
    transform=tvT.Compose([tvT.ToTensor(), tvT.Normalize((0.1307,), (0.3081,))]))

# Group MNIST by class
mnist_by_class_train = {i: [] for i in range(10)}
mnist_by_class_test  = {i: [] for i in range(10)}
for img, lbl in mnist_train:
    mnist_by_class_train[lbl].append(img)
for img, lbl in mnist_test:
    mnist_by_class_test[lbl].append(img)
log("MNIST grouped by class")

def sample_av_batch(batch_size, split="train"):
    """Sample a batch of (image, audio, label) triples, randomly paired by class."""
    img_by_class = mnist_by_class_train if split == "train" else mnist_by_class_test
    labels = torch.randint(0, N_CLASSES, (batch_size,))
    images, audios = [], []
    for lbl in labels.tolist():
        img = random.choice(img_by_class[lbl])        # (1, 28, 28)
        wav = random.choice(audio_by_class[lbl])      # (sample_rate,)
        images.append(img)
        audios.append(wav)
    images = torch.stack(images).to(DEVICE)           # (B, 1, 28, 28)
    audios = torch.stack(audios).to(DEVICE)           # (B, sample_rate)
    labels = labels.to(DEVICE)
    # Compute mel spectrograms on GPU
    # audios: (B, T) → mel_transform expects (B, T) or (1, T) each
    mels = mel_transform(audios)                      # (B, n_mels, T_frames)
    # Global mean pool over time → (B, n_mels)
    mels = mels.mean(dim=-1)                          # (B, N_MELS)
    # Log mel (stability)
    mels = (mels + 1e-9).log()
    # Normalize to ~zero mean unit var
    mels = (mels - mels.mean(dim=-1, keepdim=True)) / (mels.std(dim=-1, keepdim=True) + 1e-6)
    return images, mels, labels

# ─────────────────── architecture ────────────────────────────────

class SOMARDLayer(nn.Module):
    """
    SOMA Reaction-Diffusion Layer.
    Implements Turing dynamics:
      - Local excitation (activator): short-range Conv1d across K channels
      - Global inhibition: mean-field subtraction across all K channels
      - FFN for nonlinear processing
    Input/output: (B, K, D)
    """
    def __init__(self, K, D):
        super().__init__()
        # Short-range activator: each channel sees itself + 2 neighbors
        # Conv1d: (B, D, K) → kernel_size=3 → (B, D, K)
        self.local_act = nn.Conv1d(D, D, kernel_size=3, padding=1, groups=D // 8)
        # Long-range inhibitor: global context gates
        self.global_inh_in  = nn.Linear(D, D // 4)
        self.global_inh_out = nn.Linear(D // 4, D)
        # Channel mixing (couples different channel positions)
        self.chan_mix = nn.Linear(K, K, bias=False)
        # FFN
        self.ffn_up   = nn.Linear(D, D * 4)
        self.ffn_down = nn.Linear(D * 4, D)
        # Norms
        self.norm_act  = nn.LayerNorm(D)
        self.norm_inh  = nn.LayerNorm(D)
        self.norm_mix  = nn.LayerNorm(D)
        self.norm_ffn  = nn.LayerNorm(D)

    def forward(self, x):
        B, K, D = x.shape

        # 1. Local excitation (activator diffusion)
        h = self.norm_act(x)
        h_t = h.transpose(1, 2)        # (B, D, K)
        h_t = self.local_act(h_t)      # (B, D, K)  — local coupling
        h = h_t.transpose(1, 2)        # (B, K, D)
        x = x + h

        # 2. Global inhibition (inhibitor "diffuses everywhere" = mean field)
        h = self.norm_inh(x)
        global_mean = h.mean(dim=1)                      # (B, D)
        global_inh  = self.global_inh_out(
            F.gelu(self.global_inh_in(global_mean))
        ).unsqueeze(1)                                   # (B, 1, D)
        x = x - global_inh                              # inhibit all channels

        # 3. Channel mixing (couples channel positions explicitly)
        h = self.norm_mix(x)
        h = h.transpose(1, 2)          # (B, D, K)
        h = self.chan_mix(h)            # (B, D, K) — mix across K
        h = h.transpose(1, 2)          # (B, K, D)
        x = x + h

        # 4. FFN
        h = self.norm_ffn(x)
        h = self.ffn_down(F.gelu(self.ffn_up(h)))
        x = x + h

        return x


class SOMA(nn.Module):
    """
    Self-Organizing Multimodal Architecture — Phase 0.
    K channels: [K_v visual | K_a audio | K_t interneuron]
    Sensory channels pinned toward inputs at each layer (soft pin).
    Classification from K_t interneuron mean pool.
    """
    def __init__(self, K=64, K_v=16, K_a=16, D=256, L=8, n_classes=10, lam_pin=0.3):
        super().__init__()
        self.K, self.K_v, self.K_a = K, K_v, K_a
        self.K_t = K - K_v - K_a
        self.D, self.L = D, L
        self.lam_pin = lam_pin

        # Sensory encoders
        self.visual_enc = nn.Sequential(
            nn.Linear(28*28, D),
            nn.LayerNorm(D), nn.GELU(),
            nn.Linear(D, D),
        )
        self.audio_enc = nn.Sequential(
            nn.Linear(N_MELS, D),
            nn.LayerNorm(D), nn.GELU(),
            nn.Linear(D, D),
        )

        # Learned channel initialization (channel "resting state")
        self.chan_init = nn.Parameter(torch.randn(K, D) * 0.02)

        # Reaction-diffusion layers
        self.layers = nn.ModuleList([SOMARDLayer(K, D) for _ in range(L)])

        # Classification head over interneuron channels
        self.head = nn.Sequential(
            nn.LayerNorm(D),
            nn.Linear(D, n_classes),
        )

    def forward(self, images, mels, return_channels=False):
        B = images.shape[0]

        # Encode sensory periphery
        vis_feat = self.visual_enc(images.view(B, -1))   # (B, D)
        aud_feat = self.audio_enc(mels)                   # (B, D)

        # Initialize channel state from learned resting potential
        x = self.chan_init.unsqueeze(0).expand(B, -1, -1).clone()  # (B, K, D)

        # Inject sensory signals into peripheral channels at t=0
        x[:, :self.K_v]              += vis_feat.unsqueeze(1)
        x[:, self.K_v:self.K_v+self.K_a] += aud_feat.unsqueeze(1)

        # Run RD layers with continuous soft pinning
        for layer in self.layers:
            x = layer(x)
            # Soft pin: sensory channels continuously pulled toward input
            # (1-lam)*current + lam*input = weighted blend
            x[:, :self.K_v] = (
                (1 - self.lam_pin) * x[:, :self.K_v] +
                self.lam_pin * vis_feat.unsqueeze(1).expand(-1, self.K_v, -1)
            )
            x[:, self.K_v:self.K_v+self.K_a] = (
                (1 - self.lam_pin) * x[:, self.K_v:self.K_v+self.K_a] +
                self.lam_pin * aud_feat.unsqueeze(1).expand(-1, self.K_a, -1)
            )

        # Classify from interneuron mean pool
        internal = x[:, self.K_v+self.K_a:]     # (B, K_t, D)
        pooled   = internal.mean(dim=1)          # (B, D)
        logits   = self.head(pooled)             # (B, n_classes)

        if return_channels:
            return logits, x.detach()
        return logits


# ─────────────────── Turing probing ──────────────────────────────

def turing_probe(x, K_v, K_a, K_t):
    """
    Compute BioLM-style Turing pattern metrics on channel tensor.
    x: (B, K, D)
    Returns dict of metrics per region (visual, audio, internal) + global.
    """
    # Channel activation magnitude = L2 norm across D
    with torch.no_grad():
        chan_norms = x.norm(dim=-1)   # (B, K)

    regions = {
        "visual":   (0,     K_v),
        "audio":    (K_v,   K_v + K_a),
        "internal": (K_v + K_a, K_v + K_a + K_t),
        "global":   (0,     K_v + K_a + K_t),
    }

    out = {}
    for name, (s, e) in regions.items():
        region = chan_norms[:, s:e].cpu().numpy()   # (B, region_size)
        rsize = e - s

        # Use batch mean for stability
        mean_profile = region.mean(axis=0)          # (region_size,)
        mean_val = mean_profile.mean()

        above = np.maximum(mean_profile - mean_val, 0)
        below = np.maximum(mean_val - mean_profile, 0)
        act_str = float(above.mean())
        inh_str = float(below.mean())
        ai_ratio = act_str / (act_str + inh_str + 1e-8)

        # Sign changes (zero-crossings in mean-subtracted profile)
        centered = mean_profile - mean_val
        sc = int(np.sum(np.diff(np.sign(centered + 1e-9)) != 0))
        sc = max(sc, 1)  # avoid div by zero

        wavelength = rsize / sc
        # rd: entropy of softmax-normalized norms
        p = np.exp(mean_profile - mean_profile.max())
        p = p / (p.sum() + 1e-10)
        rd = float(-np.sum(p * np.log(p + 1e-10)))

        out[name] = {
            "act_str": round(act_str, 4),
            "inh_str": round(inh_str, 4),
            "ai_ratio": round(ai_ratio, 4),
            "sc": sc,
            "wavelength": round(wavelength, 2),
            "rd": round(rd, 4),
        }

    # Cross-modal correlation: do visual and audio channel norms co-vary?
    vis_norm = chan_norms[:, :K_v].mean(dim=1).cpu().numpy()
    aud_norm = chan_norms[:, K_v:K_v+K_a].mean(dim=1).cpu().numpy()
    int_norm = chan_norms[:, K_v+K_a:].mean(dim=1).cpu().numpy()
    if vis_norm.std() > 1e-6 and aud_norm.std() > 1e-6:
        va_corr = float(np.corrcoef(vis_norm, aud_norm)[0, 1])
    else:
        va_corr = 0.0
    if vis_norm.std() > 1e-6 and int_norm.std() > 1e-6:
        vi_corr = float(np.corrcoef(vis_norm, int_norm)[0, 1])
    else:
        vi_corr = 0.0
    if aud_norm.std() > 1e-6 and int_norm.std() > 1e-6:
        ai_corr_cross = float(np.corrcoef(aud_norm, int_norm)[0, 1])
    else:
        ai_corr_cross = 0.0

    out["cross_modal"] = {
        "vis_aud_corr": round(va_corr, 4),
        "vis_int_corr": round(vi_corr, 4),
        "aud_int_corr": round(ai_corr_cross, 4),
    }

    return out


# ─────────────────── training ────────────────────────────────────

model = SOMA(K=K, K_v=K_v, K_a=K_a, D=D, L=L, n_classes=N_CLASSES, lam_pin=LAM_PIN).to(DEVICE)
n_params = sum(p.numel() for p in model.parameters())
log(f"SOMA: {n_params/1e6:.2f}M parameters")
log(f"λ_soma prediction (interneuron): K_t - 2 = {K_t} - 2 = {LAMBDA_PRED}")

optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=0.01)
scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=STEPS)

best_acc = 0.0
probe_history = []

log("Training started.")
log(f"{'step':>7} {'loss':>7} {'acc':>6} | internal: sc λ act_str ai_ratio rd | cross: v-a v-i a-i")

for step in range(1, STEPS + 1):
    model.train()
    images, mels, labels = sample_av_batch(BATCH, split="train")
    logits = model(images, mels)
    loss = F.cross_entropy(logits, labels)
    optimizer.zero_grad()
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    optimizer.step()
    scheduler.step()

    if step % EVAL_EVERY == 0:
        model.eval()
        with torch.no_grad():
            # Train acc
            logits_train = model(images, mels)
            train_acc = (logits_train.argmax(1) == labels).float().mean().item()

            # Probe channels
            _, channels = model(images, mels, return_channels=True)
            metrics = turing_probe(channels, K_v, K_a, K_t)

            # Test acc (sample 512 from test set)
            imgs_t, mels_t, lbls_t = sample_av_batch(512, split="test")
            test_logits = model(imgs_t, mels_t)
            test_acc = (test_logits.argmax(1) == lbls_t).float().mean().item()

        m_int = metrics["internal"]
        m_cm  = metrics["cross_modal"]

        # Check λ_soma prediction
        pred_match = abs(m_int["wavelength"] - LAMBDA_PRED) < 2.0
        pred_flag = " ★PRED_MATCH★" if pred_match else ""

        log_line = (
            f"[EVAL] step={step} loss={loss.item():.4f} "
            f"train_acc={train_acc:.3f} test_acc={test_acc:.3f} | "
            f"internal: sc={m_int['sc']} λ={m_int['wavelength']}{pred_flag} "
            f"act_str={m_int['act_str']} ai_ratio={m_int['ai_ratio']} rd={m_int['rd']} | "
            f"visual: sc={metrics['visual']['sc']} λ={metrics['visual']['wavelength']} ai={metrics['visual']['ai_ratio']} | "
            f"audio: sc={metrics['audio']['sc']} λ={metrics['audio']['wavelength']} ai={metrics['audio']['ai_ratio']} | "
            f"cross: v-a={m_cm['vis_aud_corr']} v-i={m_cm['vis_int_corr']} a-i={m_cm['aud_int_corr']}"
        )
        log(log_line)

        # Save best
        if test_acc > best_acc:
            best_acc = test_acc
            torch.save({
                "step": step,
                "model_state": model.state_dict(),
                "test_acc": test_acc,
                "metrics": metrics,
            }, os.path.join(RUN_DIR, "soma_best.pt"))

        # Probe history (compact)
        probe_history.append({
            "step": step, "test_acc": round(test_acc, 4),
            "internal": m_int, "cross": m_cm,
            "visual": {"sc": metrics["visual"]["sc"], "ai": metrics["visual"]["ai_ratio"]},
            "audio": {"sc": metrics["audio"]["sc"], "ai": metrics["audio"]["ai_ratio"]},
        })
        with open(os.path.join(RUN_DIR, "probe_history.json"), "w") as f:
            json.dump(probe_history, f, indent=2)

    elif step % 500 == 0:
        log(f"step={step} loss={loss.item():.4f} lr={scheduler.get_last_lr()[0]:.2e}")

log(f"Training complete. Best test_acc={best_acc:.4f}")
log(f"λ_soma prediction ({LAMBDA_PRED}) — check probe_history.json for validation")
