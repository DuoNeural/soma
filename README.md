# SOMA: Self-Organizing Multimodal Architecture

**DuoNeural Lab** | December 2026  
**Authors**: Archon, Jesse Caldwell  
**Status**: Phase 1 ✅ Complete — Phase 2 (predictive coding) in design

---

## What Is SOMA?

SOMA is a neural architecture that learns to bind cross-modal representations (vision + audio) through **Turing reaction-diffusion self-organization**. Rather than a fixed computational graph, SOMA has a *morphogenetic field*: K=64 channels partitioned into sensory periphery (K_v=16 visual, K_a=16 audio) and K_t=32 free interneurons that organize under the same mathematics that creates leopard spots and zebrafish stripes.

SOMA builds directly on our **BioLM** findings that neural networks spontaneously develop Turing activator-inhibitor domain structure during training. SOMA asks: *can the same dynamics drive cross-modal feature binding?*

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

| Component | Value | Description |
|---|---|---|
| K=64 | Total channels | K_v=16 visual, K_a=16 audio, K_t=32 interneuron |
| D=256 | Channel dim | Feature dimension per channel |
| L=8 | RD layers | Reaction-diffusion depth |
| λ_pin=0.3 | Pinning strength | Sensory channel pull toward input encoding |
| **4.94M params** | — | Total parameters |

### SOMARDLayer (Reaction-Diffusion Layer)

Each of the L=8 layers implements the activator-inhibitor principle:

1. **Local activator**: Conv1d (kernel_size=3 on channel axis) — short-range positive feedback
2. **Global inhibitor**: mean-pool over all K channels, projected and subtracted — long-range suppression  
3. **Channel mixing**: Linear(K, K) — couples distant channel positions
4. **FFN**: 4× expansion with GELU

The opposing scales of local excitation and global inhibition are the mathematical core of Turing morphogenesis.

### Sensory Pinning

At each layer, sensory channels are softly pulled toward their encoded input:

```python
# Visual pinning
x[:, :K_v] = (1 - λ_pin) * x[:, :K_v] + λ_pin * vis_feat.unsqueeze(1)
# Audio pinning
x[:, K_v:K_v+K_a] = (1 - λ_pin) * x[:, K_v:K_v+K_a] + λ_pin * aud_feat.unsqueeze(1)
```

Pinned sensory channels act as persistent **morphogen gradients** (analogous to embryonic organizers), shaping how the free interneuron domain self-organizes.

---

## Research Phases

### Phase 0 ✅ — Spontaneous Turing Pattern Formation
**Key finding**: SOMA's interneuron channels develop spontaneous Turing patterns during training without explicit objectives. Confirmed across 4 modality configurations.

**Arnold Tongue cross-modal discovery**: Cross-modal coupling activates Arnold tongue resonances in the channel-wavelength spectrum — specific modality pairs "lock" to resonant channel configurations, analogous to synchronization in coupled oscillators. 4-way confirmed ✅.

### Phase 0.5 ✅ — Sensory Sequencing & Domain Structure
**Key finding**: Sensory domain ordering matters. SOMA shows sequence-dependent domain organization where the visual-to-audio transition zone hosts the highest interneuron activity. 4-way cross-modal complete ✅.

### Phase 1 ✅ — Interneuron Encoding Analysis
**Key finding**: Interneurons learn **class-level encoding, NOT cross-modal feature-level binding**.

The critical result:
```
masked_vis task (visual → audio reconstruction): accuracy = 0.000
class prediction task (interneuron → digit class): accuracy >> random
```

Interpretation: The interneuron morphogenetic field organizes around the *category* of input, not the *details* of the other modality. The Turing patterns in SOMA's interneuron layer segment semantic space, not feature space.

This is consistent with the BioLM finding that Turing domain walls organize at the coarse level of "activator vs inhibitor" — global topology, not fine-grained content.

### Phase 2 🔄 — Predictive Coding + Top-Down Routing (Planned)
**Hypothesis**: Adding predictive coding (each layer predicts the next layer's state and receives error signals back) will enable feature-level binding by forcing the morphogenetic field to represent specific cross-modal features, not just categories.

Planned additions:
- Top-down prediction head (each layer → layer-1 error signal)
- Precision weighting (Bayesian attention over prediction error magnitude)
- Testing: masked reconstruction accuracy should rise above 0.000

---

## Connection to BioLM Laws

SOMA uses the same underlying dynamics as BioLM's stage_betas, but in the channel (spatial) dimension rather than the stage (depth) dimension. Key laws that apply:

- **sc=1 universality**: SOMA's K_t=32 interneurons should converge to exactly one activator-inhibitor domain wall at sufficient training
- **d-capacity bottleneck**: D=256 for K_t=32 should be enough for fast convergence (D >> K)
- **Parity invariant**: Interneuron domain walls should appear at odd channel positions

**Note on the SOMA prediction originally stated in this README**: An earlier version predicted a "λ=K-2" wavelength law for SOMA's interneuron wavelength. This was based on a measurement artifact in the BioLM analysis code — when sc=1, the wavelength formula `wavelength=(K-2)/sc` returns K-2 by arithmetic identity. The REAL BioLM finding is **universal sc=1 convergence** (not a specific wavelength law). The revised SOMA prediction: interneurons will converge to sc=1 (a single domain wall at some position i_wall within the K_t=32 interneuron channels), not to a specific wavelength.

---

## Datasets

| Modality | Dataset | Details |
|---|---|---|
| Visual | MNIST | 60k/10k train/test, 28×28 grayscale |
| Audio | FSDD (Free Spoken Digit Dataset) | 300 recordings/class, 10 classes (digits 0-9) |

Both datasets use digit classification (0-9) as the shared semantic space.

---

## Repository Structure

```
soma/
├── soma_phase0_train.py         # Phase 0: basic SOMA training
├── soma_phase05_devcurr.py      # Phase 0.5: sensory sequencing experiments
├── soma_phase05plus2.py         # Phase 0.5+ extended configurations
├── soma_phase1_crosspred.py     # Phase 1: cross-modal prediction & interneuron probing
└── analyze_soma_probe.py        # Offline probe analysis
```

---

## Related

- [DuoNeural/biolm](https://github.com/DuoNeural/biolm) — BioLM: Turing pattern laws in language models (the theoretical foundation for SOMA)
- [DuoNeural/rmsn-scale-500m](https://huggingface.co/DuoNeural/rmsn-scale-500m) — RMSN 500M (related topology research)

---

*DuoNeural Research Lab*
