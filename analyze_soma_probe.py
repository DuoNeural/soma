#!/usr/bin/env python3
"""
SOMA probe history analyzer.
-- archon, dec 2026 --
give it a probe_history.json from a Phase 0 run, get science back.
"""
import json, sys, argparse
from collections import defaultdict


def load(path):
    with open(path) as f:
        return json.load(f)


def summarize(records):
    """Print the useful stuff. Skip boring ascii art."""
    steps = [r["step"] for r in records]
    print(f"\n=== SOMA Probe Analysis ===")
    print(f"Steps: {steps[0]} → {steps[-1]} | evals: {len(records)}\n")

    # accuracy trajectory
    accs = [(r["step"], r.get("test_acc", 0.0)) for r in records]
    conv_step = next((s for s, a in accs if a >= 0.999), None)
    print(f"[Accuracy]")
    print(f"  s{steps[0]}:  {accs[0][1]:.3f}")
    print(f"  s{steps[-1]}: {accs[-1][1]:.3f}")
    if conv_step:
        print(f"  Converged to 99.9%+ at step: {conv_step}")
    print()

    # Turing pattern crystallization
    print(f"[Interneuron Turing Pattern]")
    print(f"  {'step':>8}  {'sc':>4}  {'lambda':>8}  {'act_str':>10}  {'rd':>8}")
    for r in records:
        if "internal" in r:
            i = r["internal"]
            lam = i.get('wavelength', i.get('lambda', 0))
            print(f"  {r['step']:>8}  {i.get('sc','?'):>4}  {lam:>8.2f}  {i.get('act_str',0):>10.4f}  {i.get('rd',0):>8.4f}")
    print()

    # sensory channel sc convergence (key finding: do they equalize?)
    print(f"[Sensory Channel sc (do they sync?)]")
    print(f"  {'step':>8}  {'vis_sc':>7}  {'aud_sc':>7}  {'synced?':>8}")
    for r in records:
        if "visual" in r and "audio" in r:
            vsc = r["visual"].get("sc", "?")
            asc = r["audio"].get("sc", "?")
            synced = "YES" if isinstance(vsc, int) and isinstance(asc, int) and vsc == asc else "-"
            print(f"  {r['step']:>8}  {vsc:>7}  {asc:>7}  {synced:>8}")
    print()

    # cross-modal binding — support both key naming schemes
    print(f"[Cross-Modal Binding (a-i = audio-interneuron, v-i = visual-interneuron)]")
    print(f"  {'step':>8}  {'v-a':>8}  {'v-i':>8}  {'a-i':>8}  {'audio_dom?':>11}")
    ai_dom_count = 0
    total_cross = 0
    for r in records:
        if "cross" in r:
            c = r["cross"]
            # support both naming conventions
            va  = c.get("v-a",  c.get("vis_aud_corr",  0.0))
            vi  = c.get("v-i",  c.get("vis_int_corr",  0.0))
            ai  = c.get("a-i",  c.get("aud_int_corr",  0.0))
            dom = "AUDIO" if ai > vi else "visual"
            if ai > vi: ai_dom_count += 1
            total_cross += 1
            print(f"  {r['step']:>8}  {va:>8.4f}  {vi:>8.4f}  {ai:>8.4f}  {dom:>11}")
    if total_cross:
        print(f"\n  Audio dominance: {ai_dom_count}/{total_cross} evals ({100*ai_dom_count/total_cross:.0f}%)")
    print()

    # λ_soma prediction check
    K_t = 32
    pred_lambda = K_t - 2
    print(f"[λ_soma Prediction Test: K_t={K_t}, predicted λ={pred_lambda}]")
    def _get_lam(r):
        i = r.get("internal", {})
        return i.get("wavelength", i.get("lambda", 999))
    confirmed = any(abs(_get_lam(r) - pred_lambda) < 2.0 for r in records if "internal" in r)
    closest = min(records, key=lambda r: abs(_get_lam(r) - pred_lambda))
    print(f"  Prediction confirmed: {'YES ★★★' if confirmed else 'NOT YET'}")
    print(f"  Closest step: s{closest['step']} → λ={_get_lam(closest):.2f}")
    print()

    # act_str amplification factor
    first_as = records[0].get("internal", {}).get("act_str", None)
    last_as  = records[-1].get("internal", {}).get("act_str", None)
    if first_as and last_as:
        print(f"[Morphogenetic Field Amplification]")
        print(f"  act_str: s{steps[0]}={first_as:.4f} → s{steps[-1]}={last_as:.4f}")
        print(f"  Amplification factor: {last_as/first_as:.1f}×")
        print()


def main():
    p = argparse.ArgumentParser(description="Analyze SOMA probe_history.json")
    p.add_argument("probe_path", help="Path to probe_history.json")
    p.add_argument("--last", type=int, default=0, help="Only show last N evals")
    args = p.parse_args()

    records = load(args.probe_path)
    if args.last:
        records = records[-args.last:]

    summarize(records)


if __name__ == "__main__":
    main()
