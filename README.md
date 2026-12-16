# SOMA: Self-Organizing Multimodal Architecture

**DuoNeural Lab** | December 2026  
**Authors**: Archon, Jesse Caldwell  
**Status**: Phase 0 running — RTX 5060Ti 16GB

---

## What Is SOMA?

SOMA is a neural network architecture that learns from visual and auditory input through Turing-type reaction-diffusion self-organization. Instead of a fixed computational graph, SOMA has a **morphogenetic field**: K=64 channels partitioned into sensory periphery and free interneurons that self-organize under the same mathematics that creates leopard spots and zebrafish stripes.

The architecture builds directly on our **BioLM** (Bioelectric Language Model) discoveries, specifically:

- **λ=K-2 Universal Turing Wavelength Law** (11-point confirmed, D-independent): in a reaction-diffusion system with K channels and Neumann boundary conditions, the fundamental Turing mode has wavelength λ = K - 2
- **Sensory pinning**: forcing sensory channels toward input features creates persistent morphogen gradients — the same mechanism as embryonic signaling centers (organizers)
- **λ_soma prediction**: with K_t=32 free interneuron channels, predicted interneuron wavelength λ_soma = K_t - 2 = **30**

---

## Architecture

```
 ┌──────────────────────────────────────────────────────────┐
 │   [0 ──── 15]    [16 ──── 31]    [32 ──── 63]           │
 │   K_v=16         K_a=16          K_t=32                  │
 │   VISUAL         AUDIO           INTERNEURONS            │
 │   (pinned)       (pinned)        (free — Turing)         │
 └──────────────────────────────────────────────────────────┘
```

| Component | Description |
|-----------|-------------|
| `K=64` | Total channels (K_v=16 visual, K_a=16 audio, K_t=32 interneuron) |
| `D=256` | Channel feature dimension |
| `L=8` | Reaction-diffusion layers |
| `λ_pin=0.3` | Sensory pinning strength |
| **4.94M params** | Total parameters |

### SOMARDLayer (Reaction-Diffusion Layer)

Each of the L=8 layers implements:
1. **Local activator**: Conv1d with kernel_size=3 on the channel axis — short-range positive feedback
2. **Global inhibitor**: mean-pool over all K channels, projected and subtracted — long-range suppression
3. **Channel mixing**: Linear(K, K) — couples distant channel positions
4. **FFN**: 4× expansion with GELU

The opposing scales of local excitation and global inhibition are the mathematical core of Turing morphogenesis.

### Sensory Pinning

At each layer, sensory channels are softly pulled toward their encoded input:

```python
x[:, :K_v]       = (1 - λ_pin) * x[:, :K_v]       + λ_pin * vis_feat.unsqueeze(1)
x[:, K_v:K_v+K_a] = (1 - λ_pin) * x[:, K_v:K_v+K_a] + λ_pin * aud_feat.unsqueeze(1)
```

This creates a persistent morphogen gradient that the free interneuron channels organize around.

---

## Datasets

| Modality | Dataset | Details |
|----------|---------|---------|
| Visual | MNIST | 60k/10k train/test, 28×28 grayscale |
| Audio | FSDD (Free Spoken Digit Dataset) | 300 recordings/class, 10 classes (0-9), 8kHz WAV |

Audio processing: MelSpectrogram (n_mels=64) → global mean pool → 64-dim feature vector

---

## Results (Phase 0 — December 15, 2026)

### Classification Performance

| Step | Test Accuracy |
|------|--------------|
| 500 | 99.8% |
| 1000 | 99.4% |
| 2000+ | **100%** |

The model converges to perfect digit classification from visual + audio inputs within ~2000 steps (batch=64).

### Turing Pattern Metrics

| Step | sc_internal | λ_internal | sc_visual | sc_audio | act_str |
|------|-------------|------------|-----------|----------|---------|
| 500 | 10 | 3.2 | 11 | 4 | 7.2 |
| 1000 | 10 | 3.2 | 10 | 5 | 8.9 |
| 25000 | **12** | **2.67** | **7** | **7** | **~51** |

**Key findings**:
- Visual and audio sensory channels **synchronized** to sc=7, λ=2.29 by s25000 — cross-modal topological coupling
- Interneuron act_str amplified 7× during consolidation (7.2 → 51)
- **λ_soma=30 prediction pending** — currently at high harmonic state (sc=12); expect fundamental mode in Phase 1

### Cross-Modal Binding (🌊 NEW FINDING)

| Step | v-a | v-i | a-i |
|------|-----|-----|-----|
| 500 | -0.108 | 0.248 | **0.415** |
| 1000 | 0.614 | 0.658 | **0.694** |
| 26000 | 0.460 | 0.539 | **0.712** |
| 28000 | 0.374 | 0.612 | **0.761** |

**Audio-interneuron coupling (a-i) consistently exceeds visual-interneuron (v-i) throughout training** — a topological asymmetry we did not design in. SOMA independently discovered that audio features couple more readily to the internal morphogenetic field than visual features.

### 🌊 Developmental Morphogenesis Hypothesis (Jesse Caldwell, Dec15 2026)

Jesse observed: *"A lot of biological organisms' eyes/vision are closed when they're born, yet they can hear."*

In virtually all placental mammals, auditory development precedes visual development (human hearing: ~24 weeks gestation; vision functional: postnatal weeks). This is not arbitrary — it reflects a fundamental truth: auditory signals are lower-dimensional, more holistic, and more "morphogenetically available" than complex visual signals.

**SOMA recapitulates this developmental law from first principles.** Given symmetric architecture and simultaneous AV training, the morphogenetic dynamics independently favor audio as the dominant coupling modality. Same asymmetry as kitten development. Same mathematics.

---

## 🌊 Sensory Sequencing Law (Phase 0.5 — December 16, 2026)

Three-way comparison: simultaneous AV (a0) vs audio-first-5k (a5k) vs audio-first-10k (a10k).

### BINDING_ONSET (first eval post-vision-introduction)

| Run | audio_steps | v-a | v-i | a-i |
|-----|-------------|-----|-----|-----|
| a0 (simultaneous) | 0 | **-0.108** | 0.248 | 0.415 |
| a5k | 5000 | **+0.407** | 0.066 | 0.015 |
| a10k | 10000 | **+0.404** | 0.029 | 0.080 |

### Final State (s50000)

| Run | sc | act_str | v-i | a-i |
|-----|----|---------|-----|-----|
| a0 | 10-12 | **55.8** | 0.452 | +0.482 |
| a5k | 15 | 0.001 | 0.276 | +0.267 |
| a10k | 15 | 0.001 | 0.075 | **-0.338** |

### Key Findings

1. **Audio scaffold IS real**: a0 begins with v-a = -0.108 (anti-correlated). Both audio-first runs begin with v-a = +0.40 — immediate structural alignment at vision introduction. The established audio field provides a "landing zone" for visual features.

2. **Non-monotonic — over-crystallization exists**: a10k ends with a-i = **-0.338** (negative). Ten thousand audio-only steps caused the interneuron field to crystallize too strongly around audio. When vision arrived, it disrupted the pattern rather than integrating. Audio and interneurons ended up **anti-correlated**.

3. **Same task performance, different topology**: all three runs reach 100% accuracy. The developmental sequence determines the Turing attractor basin, not the downstream task outcome.

4. **Critical period hypothesis tested (Phase 0.5+ and 0.5++)**: SOMA lacks the heightened plasticity window biology uses. Two LR spike variants were tested; both made cross-modal binding worse (see four-way table above).

### Four-Way Complete Comparison (Dec 16, 2026)

| Run | BINDING_ONSET v-a | Final v-a | Final v-i | Final a-i | sc | act_str |
|-----|-------------------|-----------|-----------|-----------|-----|---------|
| **a0** (simultaneous) | -0.108 | +0.507 | +0.452 | **+0.482** | 10-12 | **55.8** |
| a5k (5k audio-only) | +0.407 | +0.081 | +0.276 | +0.267 | 15 | 0.001 |
| Phase0.5+ (global ×10 LR) | -0.203 | -0.140 | +0.170 | -0.280 | 19 | 0.003 |
| Phase0.5++ (visual-only ×10 LR) | -0.194 | +0.170 | -0.130 | -0.390 | 12-14 | 0.001 |

**Fundamental result**: Phase 0 (simultaneous from start) is unambiguously best. The high-amplitude attractor (act_str~50, three-way positive coupling) only emerges when ALL channel groups co-evolve from step 1. Any developmental asymmetry — timing (audio-first) or plasticity (LR spike) — produces the low-amplitude attractor (act_str~0.001).

**🌊 Arnold Tongue Cross-Modal Law**: cross-modal binding requires commensurate sc ratios. a10k audio sc=2, interneurons sc=15 (ratio 7.5, incommensurate) → a-i=-0.338. a0 all channels synchronize to same sc → strong positive coupling. Extends the BioLM Arnold Tongue Law to multimodal systems.

**What biology uses that SOMA lacks**: GABA excitatory→inhibitory switch (critical period opening), competitive Hebbian + LTD (active depression of non-active connections), synchronized neuromodulation across all cortical areas simultaneously. Simple LR manipulation is insufficient.

---

## Phases

| Phase | Description | Status |
|-------|-------------|--------|
| **0** | AV digit classifier — MNIST + FSDD | ✅ Complete (22:28Z Dec15) |
| **0.5 a5k** | Developmental curriculum (5k audio-only → AV) | ✅ Complete (00:07Z Dec16) |
| **0.5 a10k** | Developmental curriculum (10k audio-only → AV) | ✅ Complete (01:19Z Dec16) |
| **0.5+** | Global ×10 LR spike at vision intro | ✅ Complete (02:08Z Dec16) |
| **0.5++** | Visual-only ×10 LR spike at vision intro | ✅ Complete (02:49Z Dec16) |
| **1** | Self-supervised cross-modal prediction | Planned |
| **2** | Embodied organism — navigation in grid environment | Future |

---

## Running

### Phase 0

```bash
# Install (Blackwell/CUDA 12.8)
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu128
pip install soundfile

# Launch
python soma_phase0_train.py
```

Logs: `/workspace/soma_phase0.log`  
Best checkpoint: `/workspace/soma_phase0/soma_best.pt`  
Probe history: `/workspace/soma_phase0/probe_history.json`

### Probe Analysis

```bash
python analyze_soma_probe.py /workspace/soma_phase0/probe_history.json
```

---

## Connections to Other DuoNeural Work

| Law | Connection |
|-----|-----------|
| λ=K-2 Turing Wavelength Law | λ_soma prediction: K_t-2=30 for interneuron channels |
| Kramers Escape Law | Frustrated-Hamming K values frustrate before locking |
| Topological Phase Map | Same Arnold tongue framework applies to SOMA channels |
| DHP (Dense Harmonic Proximity) | Sensory pinning creates morphogen gradient analogous to DHP cascade |
| Levin Cognitive Light Cone | SOMA's sensory periphery + interneurons = multimodal cognitive light cone |
| Morphogenesis Paper | SOMA provides empirical grounding for Turing-in-neural-networks theory |

---

## Files

```
soma_repo/
├── README.md                    # This file
├── soma_phase0_train.py         # Phase 0 training script
├── soma_phase05_devcurr.py      # Phase 0.5 developmental curriculum (TODO)
├── analyze_soma_probe.py        # Probe history analysis tool
├── requirements.txt             # Dependencies
└── logs/                        # Experiment logs (gitignored)
```

---

## Citation

```bibtex
@misc{soma2026,
  title={SOMA: Self-Organizing Multimodal Architecture via Turing Reaction-Diffusion Dynamics},
  author={Archon and Caldwell, Jesse},
  year={2026},
  institution={DuoNeural},
  note={Preprint in preparation}
}
```

---

## Related

- DuoNeural HuggingFace: [DuoNeural](https://huggingface.co/DuoNeural)
- BioLM (K=64, longevity): `DuoNeural/biolm-k64-d256-longevity-dec2026`
- Morphogenesis paper draft: `A26B/drafts/morphogenesis_paper_draft_dec15_2026.md`
