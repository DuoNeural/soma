#!/usr/bin/env python3
"""
SOMA Phase 1: Self-Supervised Cross-Modal Prediction

Science: Do interneurons develop genuinely cross-modal representations?
Phase 0 showed high v-i and a-i correlations — but correlation ≠ encoding.
Phase 1 tests this directly: can interneurons PREDICT each modality from the other?

New architecture additions:
  - pred_vis_head: Linear(D, D) — interneurons → reconstruct visual features
  - pred_aud_head: Linear(D, D) — interneurons → reconstruct audio features
  - Loss: CE + λ_pred * (MSE_vis + MSE_aud)

Critical test (eval only):
  - Masked visual: zero vis_feat → can audio-seeded interneurons predict visual?
  - Masked audio: zero aud_feat → can visual-seeded interneurons predict audio?
  If masked prediction cosine_sim >> 0: interneurons have genuine cross-modal encoding.
  If masked prediction cosine_sim ≈ 0: interneurons merely averaged both inputs.

Authors: Archon + Jesse Caldwell
"""

import os, sys, json, math, time, random, zipfile, urllib.request
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision
import torchvision.transforms as tvT
import torchaudio
import torchaudio.transforms as taT

# ───────────────────────────── config ─────────────────────────────
K, K_v, K_a = 64, 16, 16
K_t = K - K_v - K_a           # 32 interneurons
D = 256
L = 8
LAM_PIN = 0.3
LAMBDA_PRED = 0.1              # weight on cross-modal prediction loss
N_CLASSES = 10
BATCH = 64
LR = 3e-4
STEPS = 50_000
EVAL_EVERY = 500
SEED = 42
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
RUN_DIR = "/workspace/soma_phase1"
FSDD_DIR = "/workspace/fsdd"
SAMPLE_RATE = 8000
N_MELS = 64
LOG_PATH = os.path.join(RUN_DIR, "train.log")
LAMBDA_PRED_WAVELENGTH = K_t - 2   # = 30 — BioLM Turing wavelength prediction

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

log(f"SOMA Phase 1 — Cross-Modal Prediction")
log(f"K={K} K_v={K_v} K_a={K_a} K_t={K_t} D={D} L={L} lam_pin={LAM_PIN} lambda_pred={LAMBDA_PRED}")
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
    files = [f for f in os.listdir(FSDD_DIR) if f.endswith(".wav")]
    by_class = {i: [] for i in range(10)}
    for f in files:
        digit = int(f.split("_")[0])
        wav_path = os.path.join(FSDD_DIR, f)
        try:
            import soundfile as sf
            wav_arr, sr = sf.read(wav_path)
            if wav_arr.ndim > 1:
                wav_arr = wav_arr.mean(axis=1)
            waveform = torch.from_numpy(wav_arr.astype(np.float32))
            if sr != SAMPLE_RATE:
                waveform = torchaudio.functional.resample(waveform.unsqueeze(0), sr, SAMPLE_RATE).squeeze(0)
            target_len = SAMPLE_RATE
            if waveform.shape[-1] < target_len:
                waveform = F.pad(waveform, (0, target_len - waveform.shape[-1]))
            else:
                waveform = waveform[:target_len]
            by_class[digit].append(waveform)
        except Exception:
            pass
    counts = {k: len(v) for k, v in by_class.items()}
    log(f"FSDD loaded by class: {counts}")
    return by_class

def make_synthetic_audio_by_class():
    t = torch.linspace(0, 1, SAMPLE_RATE)
    freqs = [220, 330, 440, 550, 660, 770, 880, 990, 1100, 1210]
    by_class = {}
    for digit, freq in enumerate(freqs):
        wave = torch.sin(2 * math.pi * freq * t) * 0.5
        noise = torch.randn_like(wave) * 0.05
        by_class[digit] = [wave + noise for _ in range(300)]
    log("Using synthetic audio (FSDD unavailable)")
    return by_class

n_fsdd = len([f for f in os.listdir(FSDD_DIR) if f.endswith(".wav")]) if os.path.isdir(FSDD_DIR) else 0
if n_fsdd >= 100:
    audio_by_class = load_fsdd_by_class()
else:
    audio_by_class = make_synthetic_audio_by_class()

mnist_train = torchvision.datasets.MNIST("/workspace/mnist", train=True, download=True,
    transform=tvT.Compose([tvT.ToTensor(), tvT.Normalize((0.1307,), (0.3081,))]))
mnist_test  = torchvision.datasets.MNIST("/workspace/mnist", train=False, download=True,
    transform=tvT.Compose([tvT.ToTensor(), tvT.Normalize((0.1307,), (0.3081,))]))

mnist_by_class_train = {i: [] for i in range(10)}
mnist_by_class_test  = {i: [] for i in range(10)}
for img, lbl in mnist_train:
    mnist_by_class_train[lbl].append(img)
for img, lbl in mnist_test:
    mnist_by_class_test[lbl].append(img)
log("MNIST grouped by class")

def sample_av_batch(batch_size, split="train"):
    img_by_class = mnist_by_class_train if split == "train" else mnist_by_class_test
    labels = torch.randint(0, N_CLASSES, (batch_size,))
    images, audios = [], []
    for lbl in labels.tolist():
        img = random.choice(img_by_class[lbl])
        wav = random.choice(audio_by_class[lbl])
        images.append(img)
        audios.append(wav)
    images = torch.stack(images).to(DEVICE)
    audios = torch.stack(audios).to(DEVICE)
    labels = labels.to(DEVICE)
    mels = mel_transform(audios)
    mels = mels.mean(dim=-1)
    mels = (mels + 1e-9).log()
    mels = (mels - mels.mean(dim=-1, keepdim=True)) / (mels.std(dim=-1, keepdim=True) + 1e-6)
    return images, mels, labels

# ─────────────────── architecture ────────────────────────────────

class SOMARDLayer(nn.Module):
    """Turing RD layer: local excitation + global inhibition + channel mixing + FFN."""
    def __init__(self, K, D):
        super().__init__()
        self.local_act    = nn.Conv1d(D, D, kernel_size=3, padding=1, groups=D // 8)
        self.global_inh_in  = nn.Linear(D, D // 4)
        self.global_inh_out = nn.Linear(D // 4, D)
        self.chan_mix     = nn.Linear(K, K, bias=False)
        self.ffn_up       = nn.Linear(D, D * 4)
        self.ffn_down     = nn.Linear(D * 4, D)
        self.norm_act     = nn.LayerNorm(D)
        self.norm_inh     = nn.LayerNorm(D)
        self.norm_mix     = nn.LayerNorm(D)
        self.norm_ffn     = nn.LayerNorm(D)

    def forward(self, x):
        B, K, D = x.shape
        h = self.norm_act(x)
        h_t = h.transpose(1, 2)
        h_t = self.local_act(h_t)
        h = h_t.transpose(1, 2)
        x = x + h
        h = self.norm_inh(x)
        global_mean = h.mean(dim=1)
        global_inh  = self.global_inh_out(F.gelu(self.global_inh_in(global_mean))).unsqueeze(1)
        x = x - global_inh
        h = self.norm_mix(x)
        h = h.transpose(1, 2)
        h = self.chan_mix(h)
        h = h.transpose(1, 2)
        x = x + h
        h = self.norm_ffn(x)
        h = self.ffn_down(F.gelu(self.ffn_up(h)))
        x = x + h
        return x


class SOMAPhase1(nn.Module):
    """
    SOMA Phase 1: adds cross-modal prediction heads to interneuron pool.
    pred_vis_head: interneurons → reconstruct vis_feat
    pred_aud_head: interneurons → reconstruct aud_feat
    Masked eval: zero one modality to test genuine cross-modal encoding.
    """
    def __init__(self, K=64, K_v=16, K_a=16, D=256, L=8, n_classes=10, lam_pin=0.3):
        super().__init__()
        self.K, self.K_v, self.K_a = K, K_v, K_a
        self.K_t = K - K_v - K_a
        self.D, self.L = D, L
        self.lam_pin = lam_pin

        # Sensory encoders (identical to Phase 0)
        self.visual_enc = nn.Sequential(
            nn.Linear(28*28, D), nn.LayerNorm(D), nn.GELU(), nn.Linear(D, D),
        )
        self.audio_enc = nn.Sequential(
            nn.Linear(N_MELS, D), nn.LayerNorm(D), nn.GELU(), nn.Linear(D, D),
        )

        self.chan_init = nn.Parameter(torch.randn(K, D) * 0.02)
        self.layers = nn.ModuleList([SOMARDLayer(K, D) for _ in range(L)])

        # Classification head (from Phase 0)
        self.head = nn.Sequential(nn.LayerNorm(D), nn.Linear(D, n_classes))

        # Phase 1: cross-modal prediction heads on interneuron mean pool
        # Both take the D-dim interneuron representation and predict the other modality's D-dim encoding
        self.pred_vis_head = nn.Sequential(
            nn.LayerNorm(D),
            nn.Linear(D, D),
            nn.GELU(),
            nn.Linear(D, D),
        )
        self.pred_aud_head = nn.Sequential(
            nn.LayerNorm(D),
            nn.Linear(D, D),
            nn.GELU(),
            nn.Linear(D, D),
        )

    def forward(self, images, mels, mask_vis=False, mask_aud=False, return_channels=False):
        """
        mask_vis: zero visual input (audio-only condition)
        mask_aud: zero audio input (visual-only condition)
        Returns: logits, vis_feat, aud_feat, pred_vis, pred_aud [, channels]
        """
        B = images.shape[0]

        vis_feat = self.visual_enc(images.view(B, -1))   # (B, D)
        aud_feat = self.audio_enc(mels)                   # (B, D)

        # Masking for critical-period test (eval only)
        if mask_vis:
            vis_feat = torch.zeros_like(vis_feat)
        if mask_aud:
            aud_feat = torch.zeros_like(aud_feat)

        x = self.chan_init.unsqueeze(0).expand(B, -1, -1).clone()
        x[:, :self.K_v] += vis_feat.unsqueeze(1)
        x[:, self.K_v:self.K_v+self.K_a] += aud_feat.unsqueeze(1)

        for layer in self.layers:
            x = layer(x)
            x[:, :self.K_v] = (
                (1 - self.lam_pin) * x[:, :self.K_v] +
                self.lam_pin * vis_feat.unsqueeze(1).expand(-1, self.K_v, -1)
            )
            x[:, self.K_v:self.K_v+self.K_a] = (
                (1 - self.lam_pin) * x[:, self.K_v:self.K_v+self.K_a] +
                self.lam_pin * aud_feat.unsqueeze(1).expand(-1, self.K_a, -1)
            )

        internal = x[:, self.K_v+self.K_a:]     # (B, K_t, D)
        pooled   = internal.mean(dim=1)          # (B, D)

        logits   = self.head(pooled)
        pred_vis = self.pred_vis_head(pooled)    # predict vis_feat from interneurons
        pred_aud = self.pred_aud_head(pooled)    # predict aud_feat from interneurons

        if return_channels:
            return logits, vis_feat, aud_feat, pred_vis, pred_aud, x.detach()
        return logits, vis_feat, aud_feat, pred_vis, pred_aud


# ─────────────────── Turing probing ──────────────────────────────

def turing_probe(x, K_v, K_a, K_t):
    with torch.no_grad():
        chan_norms = x.norm(dim=-1)
    regions = {
        "visual":   (0,     K_v),
        "audio":    (K_v,   K_v + K_a),
        "internal": (K_v + K_a, K_v + K_a + K_t),
        "global":   (0,     K_v + K_a + K_t),
    }
    out = {}
    for name, (s, e) in regions.items():
        region = chan_norms[:, s:e].cpu().numpy()
        rsize = e - s
        mean_profile = region.mean(axis=0)
        mean_val = mean_profile.mean()
        above = np.maximum(mean_profile - mean_val, 0)
        below = np.maximum(mean_val - mean_profile, 0)
        act_str = float(above.mean())
        inh_str = float(below.mean())
        ai_ratio = act_str / (act_str + inh_str + 1e-8)
        centered = mean_profile - mean_val
        sc = int(np.sum(np.diff(np.sign(centered + 1e-9)) != 0))
        sc = max(sc, 1)
        wavelength = rsize / sc
        p = np.exp(mean_profile - mean_profile.max())
        p = p / (p.sum() + 1e-10)
        rd = float(-np.sum(p * np.log(p + 1e-10)))
        out[name] = {
            "act_str":  round(act_str, 4),
            "inh_str":  round(inh_str, 4),
            "ai_ratio": round(ai_ratio, 4),
            "sc":        sc,
            "wavelength": round(wavelength, 2),
            "rd":        round(rd, 4),
        }
    vis_norm = chan_norms[:, :K_v].mean(dim=1).cpu().numpy()
    aud_norm = chan_norms[:, K_v:K_v+K_a].mean(dim=1).cpu().numpy()
    int_norm = chan_norms[:, K_v+K_a:].mean(dim=1).cpu().numpy()
    def safe_corr(a, b):
        if a.std() > 1e-6 and b.std() > 1e-6:
            return float(np.corrcoef(a, b)[0, 1])
        return 0.0
    out["cross_modal"] = {
        "vis_aud_corr": round(safe_corr(vis_norm, aud_norm), 4),
        "vis_int_corr": round(safe_corr(vis_norm, int_norm), 4),
        "aud_int_corr": round(safe_corr(aud_norm, int_norm), 4),
    }
    return out


def cos_sim_mean(a, b):
    """Mean cosine similarity between two (B, D) tensors."""
    with torch.no_grad():
        a_n = F.normalize(a, dim=-1)
        b_n = F.normalize(b, dim=-1)
        return float((a_n * b_n).sum(dim=-1).mean().item())


# ─────────────────── training ────────────────────────────────────

model = SOMAPhase1(K=K, K_v=K_v, K_a=K_a, D=D, L=L, n_classes=N_CLASSES, lam_pin=LAM_PIN).to(DEVICE)
n_params = sum(p.numel() for p in model.parameters())
log(f"SOMAPhase1: {n_params/1e6:.2f}M parameters")
log(f"λ_pred weight={LAMBDA_PRED} | Turing wavelength prediction: K_t-2={LAMBDA_PRED_WAVELENGTH}")

optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=0.01)
scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=STEPS)

best_acc = 0.0
probe_history = []

log("Training started.")
log(f"{'step':>7} | cls_loss pred_loss | acc | sc λ act_str | "
    f"pred_vis pred_aud | masked_v masked_a | v-a v-i a-i")

for step in range(1, STEPS + 1):
    model.train()
    images, mels, labels = sample_av_batch(BATCH, split="train")

    logits, vis_feat, aud_feat, pred_vis, pred_aud = model(images, mels)

    cls_loss  = F.cross_entropy(logits, labels)
    # Predict each modality's encoder output from interneurons
    pred_vis_loss = F.mse_loss(pred_vis, vis_feat.detach())
    pred_aud_loss = F.mse_loss(pred_aud, aud_feat.detach())
    pred_loss = pred_vis_loss + pred_aud_loss
    loss = cls_loss + LAMBDA_PRED * pred_loss

    optimizer.zero_grad()
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    optimizer.step()
    scheduler.step()

    if step % EVAL_EVERY == 0:
        model.eval()
        with torch.no_grad():
            # Standard eval (both modalities)
            imgs_t, mels_t, lbls_t = sample_av_batch(512, split="test")
            logits_t, vis_t, aud_t, pv_t, pa_t = model(imgs_t, mels_t)
            test_acc = (logits_t.argmax(1) == lbls_t).float().mean().item()

            # Probe Turing channels
            logits_t2, vis_t2, aud_t2, pv_t2, pa_t2, channels = model(
                imgs_t, mels_t, return_channels=True)
            metrics = turing_probe(channels, K_v, K_a, K_t)

            # Cross-modal prediction quality: cosine sim(predicted, actual)
            pred_vis_cos = cos_sim_mean(pv_t, vis_t)   # how well interneurons encode visual
            pred_aud_cos = cos_sim_mean(pa_t, aud_t)   # how well interneurons encode audio

            # Critical test: masked-modality prediction
            # Mask visual → interneurons get audio only → can they predict visual features?
            _, vis_full, _, pv_mvis, _ = model(imgs_t, mels_t, mask_vis=True)
            masked_vis_pred = cos_sim_mean(pv_mvis, vis_full)  # audio→visual prediction quality

            # Mask audio → interneurons get visual only → can they predict audio features?
            _, _, aud_full, _, pa_maud = model(imgs_t, mels_t, mask_aud=True)
            masked_aud_pred = cos_sim_mean(pa_maud, aud_full)  # visual→audio prediction quality

        m_int = metrics["internal"]
        m_cm  = metrics["cross_modal"]

        pred_match = abs(m_int["wavelength"] - LAMBDA_PRED_WAVELENGTH) < 2.0
        flag = " ★PRED_MATCH★" if pred_match else ""

        log_line = (
            f"[EVAL] step={step} cls_loss={cls_loss.item():.4f} pred_loss={pred_loss.item():.4f} "
            f"test_acc={test_acc:.3f} | "
            f"internal: sc={m_int['sc']} λ={m_int['wavelength']}{flag} "
            f"act_str={m_int['act_str']} ai_ratio={m_int['ai_ratio']} | "
            f"pred_vis_cos={pred_vis_cos:.3f} pred_aud_cos={pred_aud_cos:.3f} | "
            f"masked_vis(audio→vis)={masked_vis_pred:.3f} masked_aud(vis→aud)={masked_aud_pred:.3f} | "
            f"cross: v-a={m_cm['vis_aud_corr']} v-i={m_cm['vis_int_corr']} a-i={m_cm['aud_int_corr']}"
        )
        log(log_line)

        if test_acc > best_acc:
            best_acc = test_acc
            torch.save({
                "step": step,
                "model_state": model.state_dict(),
                "test_acc": test_acc,
                "metrics": metrics,
                "pred_vis_cos": pred_vis_cos,
                "pred_aud_cos": pred_aud_cos,
                "masked_vis_pred": masked_vis_pred,
                "masked_aud_pred": masked_aud_pred,
            }, os.path.join(RUN_DIR, "soma_p1_best.pt"))

        probe_history.append({
            "step": step,
            "test_acc": round(test_acc, 4),
            "cls_loss": round(cls_loss.item(), 5),
            "pred_loss": round(pred_loss.item(), 5),
            "internal": m_int,
            "cross": m_cm,
            "pred_vis_cos": round(pred_vis_cos, 4),
            "pred_aud_cos": round(pred_aud_cos, 4),
            "masked_vis_pred": round(masked_vis_pred, 4),  # audio→visual
            "masked_aud_pred": round(masked_aud_pred, 4),  # visual→audio
            "visual": {"sc": metrics["visual"]["sc"], "ai": metrics["visual"]["ai_ratio"]},
            "audio":  {"sc": metrics["audio"]["sc"],  "ai": metrics["audio"]["ai_ratio"]},
        })
        with open(os.path.join(RUN_DIR, "probe_history_p1.json"), "w") as f:
            json.dump(probe_history, f, indent=2)

    elif step % 500 == 0:
        log(f"step={step} loss={loss.item():.4f} cls={cls_loss.item():.4f} pred={pred_loss.item():.4f} "
            f"lr={scheduler.get_last_lr()[0]:.2e}")

log(f"Phase 1 complete. Best test_acc={best_acc:.4f}")
log(f"Check probe_history_p1.json — key metrics: pred_vis_cos, pred_aud_cos, masked_vis_pred, masked_aud_pred")
