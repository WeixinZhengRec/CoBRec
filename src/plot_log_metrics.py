#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Parse TiCoSeRec training log to extract metrics across epochs and plot line charts,
marking the best point for each metric. Supports extracting:
- Validation metrics: {'stage': 'valid', 'epoch': 38, 'HIT@5': '0.0124', 'NDCG@5': '0.0076', ...}
- Test metrics:       {'stage': 'test',  'epoch': 44, 'HIT@5': '0.0021', 'NDCG@5': '0.0013', ...}
- Loss metrics:       {'epoch': 44, 'rec_avg_loss': '1.5335', 'joint_avg_loss': '11.1908', 'cl_avg_loss': '96.5735', 'cl_pair_0_loss': '96.5735'}

Usage:
  python plot_log_metrics.py --log /path/to/ticose.log --outdir ./plots

You can verify parsing without plotting (no matplotlib required) using:
  python plot_log_metrics.py --no-plot

This script is robust to key order and minor spacing differences in the dict-like segments.
"""
from __future__ import annotations

import argparse
import ast
import os
import re
import sys
from typing import Dict, List, Tuple

# Optional import wrapped in try/except so --no-plot can work without matplotlib
try:
    import matplotlib.pyplot as plt  # type: ignore
except Exception:  # pragma: no cover - plotting is optional
    plt = None


# Regex to locate dict-like segments without crossing nested braces.
# We'll look for blocks containing specific markers.
# Note: We deliberately avoid re.DOTALL and instead match any char except braces to stay within a single dict.
DICT_BLOCK_PATTERN = re.compile(r"\{[^{}]*\}")

# Target markers
VALID_MARKER = re.compile(r"'stage'\s*:\s*'valid'")
TEST_MARKER = re.compile(r"'stage'\s*:\s*'test'")

# Some logs have only validation metrics without 'stage', using capital 'Epoch'
EPOCH_MARKER = re.compile(r"'Epoch'\s*:\s*")

# Loss keys presence checks (we don't assume fixed order)
LOSS_KEYS = [
    'rec_avg_loss',
    'joint_avg_loss',
    'cl_avg_loss',
    'cl_pair_0_loss',
]


def safe_literal_eval(dstr: str) -> dict:
    """Safely parse a Python-like dict string with single or double quotes.
    Falls back to returning an empty dict on failure.
    """
    try:
        return ast.literal_eval(dstr)
    except Exception:
        # Try a permissive approach: normalize quotes for keys
        try:
            # Replace fancy whitespace and ensure quotes are consistent
            normalized = dstr
            return ast.literal_eval(normalized)
        except Exception:
            return {}


def extract_dict_blocks(text: str) -> List[str]:
    """Extract all top-level dict-like blocks: { ... } without nested braces."""
    return [m.group(0) for m in DICT_BLOCK_PATTERN.finditer(text)]


def is_loss_block(d: dict) -> bool:
    # Accept either 'epoch' or 'Epoch' for loss blocks
    return ('epoch' in d or 'Epoch' in d) and all(k in d for k in LOSS_KEYS)


def coerce_float(v):
    try:
        return float(v)
    except Exception:
        return None


def coerce_int(v):
    try:
        return int(v)
    except Exception:
        try:
            return int(float(v))
        except Exception:
            return None


def parse_log(log_path: str):
    """Parse the log file and return three dicts keyed by epoch.
    Returns:
      valid_by_epoch: Dict[int, Dict[str, float]] metrics for validation
      test_by_epoch:  Dict[int, Dict[str, float]] metrics for test
      losses_by_epoch: Dict[int, Dict[str, float]] loss metrics
    """
    with open(log_path, 'r', encoding='utf-8', errors='ignore') as f:
        txt = f.read()

    blocks = extract_dict_blocks(txt)
    valid_by_epoch: Dict[int, Dict[str, float]] = {}
    test_by_epoch: Dict[int, Dict[str, float]] = {}
    losses_by_epoch: Dict[int, Dict[str, float]] = {}

    for b in blocks:
        # Filter by markers quickly to avoid parsing everything
        if (
            VALID_MARKER.search(b)
            or TEST_MARKER.search(b)
            or EPOCH_MARKER.search(b)
            or any(k in b for k in LOSS_KEYS)
        ):
            d = safe_literal_eval(b)
            if not isinstance(d, dict):
                continue

            # Normalize keys to strings
            d = {str(k): v for k, v in d.items()}

            # Determine epoch key ('epoch' or 'Epoch')
            epoch_val = d.get('epoch', d.get('Epoch'))

            if d.get('stage') == 'valid' or ('Epoch' in d and 'stage' not in d):
                epoch = coerce_int(epoch_val)
                if epoch is None:
                    continue
                metrics = {
                    k: coerce_float(v)
                    for k, v in d.items()
                    if k not in {'stage', 'epoch', 'Epoch'} and isinstance(k, str)
                }
                metrics = {k: v for k, v in metrics.items() if v is not None}
                if metrics:
                    valid_by_epoch[epoch] = metrics

            elif d.get('stage') == 'test':
                epoch = coerce_int(epoch_val)
                if epoch is None:
                    continue
                metrics = {
                    k: coerce_float(v)
                    for k, v in d.items()
                    if k not in {'stage', 'epoch', 'Epoch'} and isinstance(k, str)
                }
                metrics = {k: v for k, v in metrics.items() if v is not None}
                if metrics:
                    test_by_epoch[epoch] = metrics

            elif is_loss_block(d):
                epoch = coerce_int(epoch_val)
                if epoch is None:
                    continue
                metrics = {k: coerce_float(d.get(k)) for k in LOSS_KEYS}
                metrics = {k: v for k, v in metrics.items() if v is not None}
                if metrics:
                    losses_by_epoch[epoch] = metrics

    return valid_by_epoch, test_by_epoch, losses_by_epoch


def ensure_outdir(outdir: str) -> None:
    os.makedirs(outdir, exist_ok=True)


def plot_metric_series(series: Dict[int, float], title: str, ylabel: str, higher_is_better: bool, outpath: str) -> Tuple[int, float]:
    """Deprecated: kept for backward compatibility; prefer combined plotting."""
    if plt is None:
        raise RuntimeError('matplotlib is not available; run without --no-plot or install matplotlib')
    epochs = sorted(series.keys())
    values = [series[e] for e in epochs]

    # Determine best point
    if higher_is_better:
        best_idx = max(range(len(values)), key=lambda i: values[i])
    else:
        best_idx = min(range(len(values)), key=lambda i: values[i])
    best_epoch, best_val = epochs[best_idx], values[best_idx]

    fig, ax = plt.subplots(figsize=(8, 4.5))
    # No markers (no dots)
    line = ax.plot(epochs, values, linewidth=1.5, label=ylabel)[0]
    # Mark best with vertical dashed line instead of a dot
    ax.axvline(best_epoch, linestyle='--', color=line.get_color(), alpha=0.3, linewidth=1.0)
    ax.set_title(title)
    ax.set_xlabel('Epoch')
    ax.set_ylabel(ylabel)
    ax.grid(True, linestyle='--', alpha=0.4)
    ax.legend([f'{ylabel} (best {best_val:.4f}@{best_epoch})'])
    fig.tight_layout()
    fig.savefig(outpath, dpi=200)
    plt.close(fig)
    return best_epoch, best_val


def plot_combined_metrics(valid_by_epoch: Dict[int, Dict[str, float]],
                          test_by_epoch: Dict[int, Dict[str, float]],
                          outdir: str) -> List[Tuple[str, str, int, float]]:
    """Plot minimal number of figures: one figure with two subplots (valid/test).
    Lines have no dots; best epochs are indicated via vertical dashed lines and legend text.
    Returns a list of best summaries: (split, metric, best_epoch, best_value).
    """
    if plt is None:
        raise RuntimeError('matplotlib is not available; run without --no-plot or install matplotlib')

    ensure_outdir(outdir)

    # Determine available metrics
    valid_metrics = set()
    for m in valid_by_epoch.values():
        valid_metrics.update(m.keys())
    test_metrics = set()
    for m in test_by_epoch.values():
        test_metrics.update(m.keys())

    # Create figure with two subplots if both present, otherwise single subplot
    have_valid = len(valid_metrics) > 0
    have_test = len(test_metrics) > 0
    if not (have_valid or have_test):
        return []

    ncols = 2 if (have_valid and have_test) else 1
    fig, axes = plt.subplots(1, ncols, figsize=(12 if ncols == 1 else 16, 5), squeeze=False)
    axes = axes[0]

    summaries: List[Tuple[str, str, int, float]] = []

    def plot_split(ax, split_name: str, by_epoch: Dict[int, Dict[str, float]], metrics: set[str]):
        if not metrics:
            ax.set_visible(False)
            return
        best_epoch_lines = []
        for metric in sorted(metrics):
            series = {e: m[metric] for e, m in by_epoch.items() if metric in m}
            if len(series) == 0:
                continue
            epochs = sorted(series.keys())
            values = [series[e] for e in epochs]
            # Best = max for metrics
            best_idx = max(range(len(values)), key=lambda i: values[i])
            best_epoch, best_val = epochs[best_idx], values[best_idx]
            line = ax.plot(epochs, values, linewidth=1.8, label=f"{metric} (best {best_val:.4f}@{best_epoch})")[0]
            # Vertical dashed line at best epoch (no dot)
            ax.axvline(best_epoch, linestyle='--', color=line.get_color(), alpha=0.25, linewidth=1.0)
            summaries.append((split_name, metric, best_epoch, best_val))
            best_epoch_lines.append(best_epoch)
        ax.set_title(f"{split_name} metrics")
        ax.set_xlabel('Epoch')
        ax.set_ylabel('Score')
        ax.grid(True, linestyle='--', alpha=0.35)
        ax.legend(fontsize=8, ncol=1, loc='best')

    if have_valid and have_test:
        plot_split(axes[0], 'valid', valid_by_epoch, valid_metrics)
        plot_split(axes[1], 'test', test_by_epoch, test_metrics)
    elif have_valid:
        plot_split(axes[0], 'valid', valid_by_epoch, valid_metrics)
    else:
        plot_split(axes[0], 'test', test_by_epoch, test_metrics)

    fig.tight_layout()
    out = os.path.join(outdir, 'metrics.png')
    fig.savefig(out, dpi=200)
    plt.close(fig)

    return summaries


def plot_losses(losses_by_epoch: Dict[int, Dict[str, float]], outdir: str) -> Dict[str, Tuple[int, float]]:
    """Plot losses using two subplots: left=rec/joint/cl_avg, right=cl_pair_0_loss.
    Returns best (min) epoch/value per loss metric.
    """
    start = 0
    ensure_outdir(outdir)
    if not losses_by_epoch:
        return {}

    if plt is None:
        raise RuntimeError('matplotlib is not available; run without --no-plot or install matplotlib')

    epochs = sorted(losses_by_epoch.keys())
    bests: Dict[str, Tuple[int, float]] = {}

    # Prepare two subplots
    fig, axes = plt.subplots(1, 2, figsize=(13.0, 5.0))
    ax_left, ax_right = axes[0], axes[1]

    colors = {
        'rec_avg_loss': '#1f77b4',
        'joint_avg_loss': '#ff7f0e',
        'cl_avg_loss': '#2ca02c',
        'cl_pair_0_loss': '#d62728',
    }

    # Left subplot: rec_avg_loss, joint_avg_loss
    left_keys = ['rec_avg_loss', 'joint_avg_loss']
    # left_keys = ['rec_avg_loss']
    for key in left_keys:
        if key not in LOSS_KEYS:
            continue
        series = {e: m[key] for e, m in losses_by_epoch.items() if key in m}
        if not series:
            continue
        se_epochs = [e for e in sorted(series.keys()) if e >= start]
        if not se_epochs:
            continue
        se_vals = [series[e] for e in se_epochs]
        line = ax_left.plot(se_epochs, se_vals, linewidth=1.4, color=colors.get(key, None), label=None)[0]
        best_idx = min(range(len(se_vals)), key=lambda i: se_vals[i])
        best_epoch, best_val = se_epochs[best_idx], se_vals[best_idx]
        ax_left.axvline(best_epoch, linestyle='--', color=line.get_color(), alpha=0.3, linewidth=1.0)
        ax_left.plot([], [], color=line.get_color(), label=f"{key} (min {best_val:.4f}@{best_epoch})")
        bests[key] = (best_epoch, best_val)

    ax_left.set_title('Losses: rec_avg_loss / joint_avg_loss')
    ax_left.set_xlabel('Epoch')
    ax_left.set_ylabel('Loss')
    ax_left.grid(True, linestyle='--', alpha=0.4)
    ax_left.legend(fontsize=9)

    # Right subplot: cl_avg_loss and cl_pair_0_loss
    right_keys = ['cl_avg_loss', 'cl_pair_0_loss']
    for key in right_keys:
        series = {e: m[key] for e, m in losses_by_epoch.items() if key in m}
        if not series:
            continue
        se_epochs = [e for e in sorted(series.keys()) if e >= start]
        if not se_epochs:
            continue
        se_vals = [series[e] for e in se_epochs]
        line = ax_right.plot(se_epochs, se_vals, linewidth=1.6, color=colors.get(key, None), label=None)[0]
        best_idx = min(range(len(se_vals)), key=lambda i: se_vals[i])
        best_epoch, best_val = se_epochs[best_idx], se_vals[best_idx]
        ax_right.axvline(best_epoch, linestyle='--', color=line.get_color(), alpha=0.3, linewidth=1.0)
        ax_right.plot([], [], color=line.get_color(), label=f"{key} (min {best_val:.4f}@{best_epoch})")
        bests[key] = (best_epoch, best_val)

    ax_right.set_title('Losses: cl_avg_loss / cl_pair_0_loss')
    ax_right.set_xlabel('Epoch')
    ax_right.set_ylabel('Loss')
    ax_right.grid(True, linestyle='--', alpha=0.4)
    ax_right.legend(fontsize=9)

    fig.tight_layout()

    out = os.path.join(outdir, 'losses.png')
    fig.savefig(out, dpi=200)
    plt.close(fig)

    return bests


def write_summary(outdir: str,
                  valid_by_epoch: Dict[int, Dict[str, float]],
                  test_by_epoch: Dict[int, Dict[str, float]],
                  losses_by_epoch: Dict[int, Dict[str, float]],
                  valid_summaries: List[Tuple[str, str, int, float]] | None,
                  loss_bests: Dict[str, Tuple[int, float]] | None) -> None:
    """Write a small CSV-like summary for convenience."""
    ensure_outdir(outdir)
    summary_path = os.path.join(outdir, 'summary.txt')
    with open(summary_path, 'w', encoding='utf-8') as f:
        f.write('# Best points per metric\n')
        if valid_summaries:
            for split, metric, ep, val in valid_summaries:
                f.write(f'{split}\t{metric}\tbest_epoch={ep}\tbest_value={val:.6f}\n')
        if loss_bests:
            for k, (ep, val) in loss_bests.items():
                f.write(f'loss\t{k}\tbest_epoch={ep}\tbest_value={val:.6f}\n')
        f.write('\n# Parsed epochs counts\n')
        f.write(f'valid_epochs={len(valid_by_epoch)}\n')
        f.write(f'test_epochs={len(test_by_epoch)}\n')
        f.write(f'loss_epochs={len(losses_by_epoch)}\n')


def main():
    parser = argparse.ArgumentParser(description='Extract metrics from ticose.log and plot curves with best points marked.')
    parser.add_argument('--log', type=str, default='/home/zwx/codes/SR/CoSeRec-change/src/KuaiRand-u10-i10-SIM-conf0.40.80.4-ui-3tsas-dropout-aligate.log', help='Path to log file')
    parser.add_argument('--outdir', type=str, default='/home/zwx/codes/SR/CoSeRec-change/src/KuaiRand-u10-i10-SIM-conf0.40.80.4-ui-3tsas-dropout-aligate', help='Output directory for figures and summary')
    parser.add_argument('--no-plot', action='store_true', help='Only parse and print summary; skip plotting (no matplotlib required)')

    args = parser.parse_args()

    if not os.path.isfile(args.log):
        print(f'Log file not found: {args.log}', file=sys.stderr)
        sys.exit(1)

    valid_by_epoch, test_by_epoch, losses_by_epoch = parse_log(args.log)

    print(f'Parsed: valid epochs={len(valid_by_epoch)}, test epochs={len(test_by_epoch)}, loss epochs={len(losses_by_epoch)}')

    ensure_outdir(args.outdir)

    valid_summaries: List[Tuple[str, str, int, float]] | None = None
    loss_bests: Dict[str, Tuple[int, float]] | None = None

    if not args.no_plot:
        if plt is None:
            print('matplotlib is not available. Install it or run with --no-plot to skip plotting.', file=sys.stderr)
            sys.exit(2)
        valid_summaries = plot_combined_metrics(valid_by_epoch, test_by_epoch, args.outdir)
        loss_bests = plot_losses(losses_by_epoch, args.outdir)
        write_summary(args.outdir, valid_by_epoch, test_by_epoch, losses_by_epoch, valid_summaries, loss_bests)
        print(f'Figures and summary written to: {args.outdir}')
    else:
        # Print a brief preview of some values as a dry-run summary
        def preview(d: Dict[int, Dict[str, float]], name: str):
            if not d:
                print(f'No {name} metrics found')
                return
            epochs = sorted(d.keys())
            first_ep, last_ep = epochs[0], epochs[-1]
            print(f'{name}: {len(epochs)} epochs, first={first_ep}, last={last_ep}')
            print(f'  metrics at epoch {last_ep}: {d[last_ep]}')

        preview(valid_by_epoch, 'valid')
        preview(test_by_epoch, 'test')
        preview(losses_by_epoch, 'loss')


if __name__ == '__main__':
    main()
