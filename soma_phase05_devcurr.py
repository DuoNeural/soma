#!/usr/bin/env python3
"""
SOMA Phase 0.5 — Developmental Curriculum Experiment.
Jesse's hypothesis: hearing before vision = stronger cross-modal binding.

Train with AUDIO ONLY for audio_steps, then introduce vision.
Compare cross-modal binding (a-i, v-i, v-a) vs simultaneous AV training.

-- archon, dec 2026 --
based on Jesse Caldwell's observation: "a lot of bio organisms' eyes/vision
are closed when they're born yet I'm pretty sure they can hear."

prediction: staged dev (audio-first) > simultaneous AV on cross-modal binding.
the auditory morphogenetic field establishes first, provides scaffold for visual.
same as: auditory cortex matures before visual cortex in every placental mammal.
"""
import os, json, math, argparse, random, time
import torch
import torch.nn as nn
import numpy as np

try:
    import soundfile as sf
    SOUNDFILE_OK = True
except ImportError:
    SOUNDFILE_OK = False
    print("[WARN] soundfile not found — audio disabled, install with: pip install soundfile")

try:
    import torchaudio
    MEL = torchaudio.transforms.MelSpectrogram(sample_rate=8000, n_mels=64, n_fft=256, hop_length=64)
    MEL_OK = True
except Exception:
    MEL_OK = False


def ts():
    return time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())


# ── Reaction-Diffusion Layer ──────────────────────────────────────────────────

class SOMARDLayer(nn.Module):
    """(B, K, D) → (B, K, D). Same architecture as Phase 0."""
    def __init__(self, K, D):
        super().__init__()
        # local activator: conv1d on channel axis
        self.act_conv = nn.Conv1d(D, D, kernel_size=3, padding=1, groups=max(1, D // 8))
        self.act_norm = nn.LayerNorm(D)
        # global inhibitor: mean-field subtraction
        self.inh_down = nn.Linear(D, D // 4)
        self.inh_up   = nn.Linear(D // 4, D)
        self.inh_norm = nn.LayerNorm(D)
        # channel mixing
        self.chan_mix = nn.Linear(K, K)
        self.chan_norm = nn.LayerNorm(D)
        # FFN
        self.ff1 = nn.Linear(D, 4 * D)
        self.ff2 = nn.Linear(4 * D, D)
        self.ff_norm = nn.LayerNorm(D)

    def forward(self, x):
        # x: (B, K, D)
        B, K, D = x.shape
        # local activator
        h = x.transpose(1, 2)          # (B, D, K)
        h = self.act_conv(h).transpose(1, 2)  # (B, K, D)
        x = self.act_norm(x + h)
        # global inhibitor
        g = x.mean(dim=1)              # (B, D)
        g = torch.relu(self.inh_down(g))
        g = self.inh_up(g).unsqueeze(1)  # (B, 1, D)
        x = self.inh_norm(x - g)
        # channel mixing
        h = self.chan_mix(x.transpose(1, 2)).transpose(1, 2)
        x = self.chan_norm(x + h)
        # FFN
        h = self.ff2(torch.nn.functional.gelu(self.ff1(x)))
        x = self.ff_norm(x + h)
        return x


# ── SOMA Model ────────────────────────────────────────────────────────────────

class SOMA(nn.Module):
    def __init__(self, K=64, K_v=16, K_a=16, D=256, L=8, lam_pin=0.3, vision_enabled=True):
        super().__init__()
        self.K, self.K_v, self.K_a = K, K_v, K_a
        self.K_t = K - K_v - K_a
        self.D, self.L, self.lam_pin = D, L, lam_pin
        self.vision_enabled = vision_enabled  # toggled mid-training

        self.vis_enc = nn.Sequential(
            nn.Linear(784, D), nn.LayerNorm(D), nn.GELU(), nn.Linear(D, D))
        self.aud_enc = nn.Sequential(
            nn.Linear(64, D), nn.LayerNorm(D), nn.GELU(), nn.Linear(D, D))

        self.chan_init = nn.Parameter(torch.randn(K, D) * 0.02)
        self.rd_layers = nn.ModuleList([SOMARDLayer(K, D) for _ in range(L)])
        self.head = nn.Sequential(nn.LayerNorm(D), nn.Linear(D, 10))

    def forward(self, images, audio_feats):
        B = audio_feats.shape[0]
        x = self.chan_init.unsqueeze(0).expand(B, -1, -1).clone()

        aud_feat = self.aud_enc(audio_feats)
        if self.vision_enabled and images is not None:
            vis_feat = self.vis_enc(images.view(B, -1))
        else:
            vis_feat = None

        for layer in self.rd_layers:
            x = layer(x)
            # sensory pinning
            if vis_feat is not None:
                x[:, :self.K_v] = (
                    (1 - self.lam_pin) * x[:, :self.K_v]
                    + self.lam_pin * vis_feat.unsqueeze(1)
                )
            x[:, self.K_v:self.K_v + self.K_a] = (
                (1 - self.lam_pin) * x[:, self.K_v:self.K_v + self.K_a]
                + self.lam_pin * aud_feat.unsqueeze(1)
            )

        interneurons = x[:, self.K_v + self.K_a:]
        logits = self.head(interneurons.mean(dim=1))
        return logits, x


# ── Turing Probe ──────────────────────────────────────────────────────────────

def turing_probe(x, K_v, K_a, K_t):
    """Compute morphogenetic field metrics."""
    with torch.no_grad():
        def region_metrics(region):
            # channel-wise mean activation
            mean_chan = region.mean(dim=(0, 2))  # (K_region,)
            sc = int(((mean_chan[1:] * mean_chan[:-1]) < 0).sum().item())
            lam = len(mean_chan) / max(sc, 1)
            pos = (mean_chan > 0).float().mean().item()
            neg = 1 - pos
            act_str = mean_chan[mean_chan > 0].mean().item() if (mean_chan > 0).any() else 0.0
            inh_str = abs(mean_chan[mean_chan < 0].mean().item()) if (mean_chan < 0).any() else 0.0
            ai_ratio = pos
            rd = mean_chan.std().item()
            return {"sc": sc, "lambda": round(lam, 2), "act_str": round(act_str, 4),
                    "inh_str": round(inh_str, 4), "ai_ratio": round(ai_ratio, 2), "rd": round(rd, 4)}

        vis_x   = x[:, :K_v]
        aud_x   = x[:, K_v:K_v + K_a]
        int_x   = x[:, K_v + K_a:]
        all_x   = x

        vis_m = region_metrics(vis_x)
        aud_m = region_metrics(aud_x)
        int_m = region_metrics(int_x)

        # cross-modal correlations (channel-mean vectors)
        vis_v = vis_x.mean(dim=(0, 2))
        aud_v = aud_x.mean(dim=(0, 2))
        int_v = int_x.mean(dim=(0, 2))

        def corr(a, b):
            a, b = a - a.mean(), b - b.mean()
            denom = (a.norm() * b.norm()).item()
            return round((a * b).sum().item() / denom, 4) if denom > 1e-8 else 0.0

        # interpolate lengths for correlation if needed
        min_len = min(len(vis_v), len(aud_v), len(int_v))
        va = corr(vis_v[:min_len], aud_v[:min_len])
        vi = corr(vis_v[:min(len(vis_v), len(int_v))], int_v[:min(len(vis_v), len(int_v))])
        ai = corr(aud_v[:min(len(aud_v), len(int_v))], int_v[:min(len(aud_v), len(int_v))])

        return {"visual": vis_m, "audio": aud_m, "internal": int_m,
                "cross": {"v-a": va, "v-i": vi, "a-i": ai}}


# ── Data Loading ──────────────────────────────────────────────────────────────

def load_fsdd_by_class(fsdd_dir):
    """Load FSDD recordings grouped by digit class."""
    by_class = {i: [] for i in range(10)}
    if not os.path.isdir(fsdd_dir):
        return by_class
    for fname in os.listdir(fsdd_dir):
        if not fname.endswith(".wav"):
            continue
        try:
            digit = int(fname.split("_")[0])
            if digit not in by_class:
                continue
            wav_path = os.path.join(fsdd_dir, fname)
            if SOUNDFILE_OK:
                wav_arr, sr = sf.read(wav_path)
                if wav_arr.ndim > 1:
                    wav_arr = wav_arr[:, 0]
                wav_t = torch.from_numpy(wav_arr.astype(np.float32)).unsqueeze(0)
            else:
                wav_t, sr = torchaudio.load(wav_path)
                wav_t = wav_t[0:1]
            if MEL_OK:
                mel = MEL(wav_t).squeeze(0)   # (n_mels, T)
                feat = mel.mean(dim=1)         # (n_mels,)
            else:
                feat = wav_t.squeeze(0)[:64]
                if feat.shape[0] < 64:
                    feat = torch.nn.functional.pad(feat, (0, 64 - feat.shape[0]))
            by_class[digit].append(feat)
        except Exception:
            pass
    return by_class


def load_mnist_by_class(split="train"):
    """Load MNIST grouped by class."""
    from torchvision import datasets, transforms
    ds = datasets.MNIST("/workspace", train=(split == "train"),
                        download=True, transform=transforms.ToTensor())
    by_class = {i: [] for i in range(10)}
    for img, lbl in ds:
        by_class[lbl.item() if hasattr(lbl, 'item') else lbl].append(img)
    return by_class


def sample_batch(mnist_bc, fsdd_bc, batch_size, device, vision_on=True):
    """Sample a mixed AV batch."""
    imgs, auds, labels = [], [], []
    for _ in range(batch_size):
        cls = random.randint(0, 9)
        lbl = torch.tensor(cls)
        aud = random.choice(fsdd_bc[cls])
        auds.append(aud)
        if vision_on and mnist_bc and mnist_bc[cls]:
            img = random.choice(mnist_bc[cls])
        else:
            img = torch.zeros(1, 28, 28)
        imgs.append(img)
        labels.append(lbl)
    return (torch.stack(imgs).to(device),
            torch.stack(auds).to(device),
            torch.stack(labels).to(device))


# ── Main Training Loop ────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="SOMA Phase 0.5 Developmental Curriculum")
    parser.add_argument("--audio-steps", type=int, default=5000,
                        help="Steps to train audio-only before vision is introduced")
    parser.add_argument("--total-steps", type=int, default=50000)
    parser.add_argument("--batch", type=int, default=64)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--eval-every", type=int, default=500)
    parser.add_argument("--K", type=int, default=64)
    parser.add_argument("--D", type=int, default=256)
    parser.add_argument("--L", type=int, default=8)
    parser.add_argument("--K-v", type=int, default=16)
    parser.add_argument("--K-a", type=int, default=16)
    parser.add_argument("--lam-pin", type=float, default=0.3)
    parser.add_argument("--fsdd-dir", type=str, default="/workspace/fsdd")
    parser.add_argument("--out-dir", type=str, default="/workspace/soma_phase05")
    parser.add_argument("--run-name", type=str, default="devcurr")
    parser.add_argument("--seed", type=int, default=42)
    # critical period simulation: LR spike when vision is introduced
    parser.add_argument("--lr-spike", type=float, default=1.0,
                        help="LR multiplier at vision introduction (1.0=no spike, 10.0=10x burst)")
    parser.add_argument("--lr-spike-steps", type=int, default=1000,
                        help="Duration of LR spike in steps")
    parser.add_argument("--lr-spike-visual-only", action="store_true",
                        help="Apply LR spike ONLY to visual encoder params (modality-specific critical period)")
    args = parser.parse_args()

    random.seed(args.seed)
    torch.manual_seed(args.seed)

    os.makedirs(args.out_dir, exist_ok=True)
    log_path   = os.path.join(args.out_dir, f"{args.run_name}.log")
    probe_path = os.path.join(args.out_dir, f"{args.run_name}_probe.json")
    ckpt_path  = os.path.join(args.out_dir, f"{args.run_name}_best.pt")

    def log(msg):
        line = f"[{ts()}] {msg}"
        print(line, flush=True)
        with open(log_path, "a") as f:
            f.write(line + "\n")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    log(f"SOMA Phase 0.5 — Developmental Curriculum")
    log(f"Jesse's hypothesis: audio-first training → stronger cross-modal binding")
    log(f"Device: {device} | {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'}")
    log(f"audio_steps={args.audio_steps} | total_steps={args.total_steps}")
    log(f"K_t prediction: K_t={args.K - args.K_v - args.K_a}, λ_soma = K_t - 2 = {args.K - args.K_v - args.K_a - 2}")

    # load data
    log("Loading FSDD...")
    fsdd_bc = load_fsdd_by_class(args.fsdd_dir)
    n_per = {k: len(v) for k, v in fsdd_bc.items()}
    log(f"FSDD: {n_per}")
    if max(n_per.values()) < 10:
        log("WARN: very few FSDD samples per class — results may be unreliable")

    log("Loading MNIST (train)...")
    mnist_bc_train = load_mnist_by_class("train")
    mnist_bc_test  = load_mnist_by_class("test")
    log("Data loaded.")

    model = SOMA(K=args.K, K_v=args.K_v, K_a=args.K_a, D=args.D, L=args.L,
                 lam_pin=args.lam_pin, vision_enabled=False).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    log(f"SOMA: {n_params/1e6:.2f}M parameters")
    log(f"Vision DISABLED for first {args.audio_steps} steps (audio-only phase)")
    if args.lr_spike > 1.0:
        mode = "visual-encoder only" if args.lr_spike_visual_only else "all params"
        log(f"CRITICAL PERIOD: LR spike ×{args.lr_spike} at vision intro for {args.lr_spike_steps} steps ({mode})")

    if args.lr_spike_visual_only and args.lr_spike > 1.0:
        # separate param groups: visual encoder vs everything else
        vis_params = list(model.vis_enc.parameters())
        vis_ids = {id(p) for p in vis_params}
        other_params = [p for p in model.parameters() if id(p) not in vis_ids]
        opt = torch.optim.AdamW([
            {"params": vis_params,   "lr": args.lr, "name": "visual_enc"},
            {"params": other_params, "lr": args.lr, "name": "rest"},
        ], weight_decay=0.01)
    else:
        opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.total_steps)
    ce = nn.CrossEntropyLoss()

    probe_history = []
    best_acc = 0.0
    vision_introduced = False

    log(f"{'step':>8}  {'phase':>10}  {'loss':>8}  {'acc':>6}")

    for step in range(1, args.total_steps + 1):
        # introduce vision at audio_steps
        if step == args.audio_steps + 1 and not vision_introduced:
            model.vision_enabled = True
            vision_introduced = True
            log(f"★★★ VISION INTRODUCED at step={step} ★★★")
            log(f"Cross-modal binding metrics from here track the developmental hypothesis.")
            if args.lr_spike > 1.0:
                # LR spike: raise LR for visual encoder only (--lr-spike-visual-only)
                # or globally (default)
                for pg in opt.param_groups:
                    if args.lr_spike_visual_only:
                        if pg.get("name") == "visual_enc":
                            pg["lr"] = args.lr * args.lr_spike
                            log(f"[CRITICAL_PERIOD_OPEN] visual_enc LR → {args.lr * args.lr_spike:.2e} (×{args.lr_spike}) | rest stays {args.lr:.2e}")
                    else:
                        pg["lr"] = args.lr * args.lr_spike
                if not args.lr_spike_visual_only:
                    log(f"[CRITICAL_PERIOD_OPEN] ALL LR → {args.lr * args.lr_spike:.2e} (×{args.lr_spike}) for {args.lr_spike_steps} steps")

        # close critical period after lr_spike_steps
        if vision_introduced and args.lr_spike > 1.0 and step == args.audio_steps + args.lr_spike_steps + 1:
            for pg in opt.param_groups:
                pg["lr"] = args.lr
            log(f"[CRITICAL_PERIOD_CLOSE] all LR → {args.lr:.2e} (spike ended)")

        phase = "audio-only" if not model.vision_enabled else "AV"
        imgs, auds, lbls = sample_batch(
            mnist_bc_train, fsdd_bc, args.batch, device,
            vision_on=model.vision_enabled)

        model.train()
        logits, x = model(imgs, auds)
        loss = ce(logits, lbls)
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        # don't step cosine scheduler during the LR spike window
        in_spike = (vision_introduced and args.lr_spike > 1.0 and
                    args.audio_steps < step <= args.audio_steps + args.lr_spike_steps)
        if not in_spike:
            sched.step()

        if step % args.eval_every == 0:
            model.eval()
            with torch.no_grad():
                imgs_t, auds_t, lbls_t = sample_batch(
                    mnist_bc_test, fsdd_bc, 512, device,
                    vision_on=model.vision_enabled)
                logits_t, x_t = model(imgs_t, auds_t)
                acc = (logits_t.argmax(1) == lbls_t).float().mean().item()

                probe = turing_probe(x_t, args.K_v, args.K_a, args.K - args.K_v - args.K_a)
                probe["step"] = step
                probe["phase"] = phase
                probe["test_acc"] = round(acc, 4)
                probe["vision_enabled"] = model.vision_enabled
                probe["lr"] = round(opt.param_groups[0]["lr"], 8)
                probe_history.append(probe)

                with open(probe_path, "w") as f:
                    json.dump(probe_history, f, indent=2)

                if acc > best_acc:
                    best_acc = acc
                    torch.save(model.state_dict(), ckpt_path)

                i = probe["internal"]
                c = probe["cross"]
                pred_match = abs(i.get("lambda", 999) - (args.K - args.K_v - args.K_a - 2)) < 2.0
                pred_flag  = " ★PRED_MATCH★" if pred_match else ""
                log(f"[EVAL:{phase}] step={step} acc={acc:.3f} | "
                    f"int: sc={i['sc']} λ={i['lambda']:.2f} act_str={i['act_str']:.4f} | "
                    f"cross: v-a={c['v-a']:.4f} v-i={c['v-i']:.4f} a-i={c['a-i']:.4f}"
                    f"{pred_flag}")

                # flag when vision introduced: highlight binding change
                if vision_introduced and step == args.audio_steps + args.eval_every:
                    log(f"[BINDING_ONSET] First eval post-vision-introduction. "
                        f"a-i={c['a-i']:.4f} v-i={c['v-i']:.4f} — compare to late audio-only baseline.")

    log(f"Phase 0.5 complete. Best acc: {best_acc:.4f}")
    log(f"Checkpoint: {ckpt_path}")
    log(f"Probe history: {probe_path}")
    log(f"To analyze: python analyze_soma_probe.py {probe_path}")


if __name__ == "__main__":
    main()
