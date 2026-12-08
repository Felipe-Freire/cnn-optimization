"""Generates and gathers all real-data v1 figures for the joint Otimização + PES Beamer deck."""

from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path
from typing import Any, Dict, List

import matplotlib.pyplot as plt
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.visualization import plot_sp_constrained_optimization_panels, set_academic_style


DATASET_PREFIX = "mc21_13p6TeV.Zee.JF17.2sigma.5M"
RESULTS_ROOT = REPO_ROOT / "results" / DATASET_PREFIX
FIGS_DIR = REPO_ROOT / "presentation" / "figs"


def _load_region_data(ieta: int, iet: int = 5, version: int = 1) -> Dict[str, Any]:
    kkt_dir = RESULTS_ROOT / "QCNN1D_KKT" / f"iet{iet}" / f"ieta{ieta}" / f"v{version}"
    pes_dir = RESULTS_ROOT / "PES_Ringer" / f"iet{iet}" / f"ieta{ieta}" / f"v{version}"

    kkt_json = json.loads((kkt_dir / "metadata" / "kkt_allocation_results.json").read_text(encoding="utf-8"))
    repro = json.loads((kkt_dir / "metadata" / "reproducibility_metadata.json").read_text(encoding="utf-8"))
    pes_sum = json.loads((pes_dir / "metadata" / "pes_final_summary.json").read_text(encoding="utf-8"))
    contract = json.loads((pes_dir / "metadata" / "region_and_contract.json").read_text(encoding="utf-8"))
    return {
        "ieta": ieta,
        "kkt": kkt_json,
        "repro": repro,
        "pes": pes_sum,
        "contract": contract,
    }


def generate_multi_ieta_summary_figure(regions: List[Dict[str, Any]], save_path: Path) -> None:
    """Plots Holdout SP comparison (left) and VU13P LUT compression (right) across ieta=0..4 (v1)."""
    set_academic_style()
    etas = [r["ieta"] for r in regions]
    x = np.arange(len(etas), dtype=np.float64)

    fig, (ax_l, ax_r) = plt.subplots(1, 2, figsize=(14.6, 5.4))

    # Left panel: Holdout SP across detectors and ieta regions
    series_cfg = [
        ("CNN1D FP32", "CNN1D FP32", "#4d4d4d", "o", -0.22),
        ("CNN1D 8 bits", "CNN1D 8 bits", "#a33030", "s", -0.11),
        ("KKT", "CNN1D KKT", "#ff7f00", "*", 0.0),
        ("Logística v1", "Logística | v1 nativa", "#1f4e79", "^", 0.12),
        ("Fisher v1", "Fisher | v1 nativa", "#1b9e77", "D", 0.23),
    ]
    for label, key_prefix, color, marker, dx in series_cfg:
        means = []
        errs = []
        for r in regions:
            sp_map = r["pes"]["sp_holdout_pct"]
            full_key = f"CNN1D KKT {r['pes']['allocation']}" if key_prefix == "CNN1D KKT" else key_prefix
            means.append(float(sp_map[full_key]["mean"]))
            errs.append(float(sp_map[full_key]["se_total_pp"]))
        ms = 11.5 if marker == "*" else 6.8
        ax_l.errorbar(
            x + dx, means, yerr=errs,
            fmt=marker, color=color, markersize=ms, elinewidth=1.4, capsize=3,
            markeredgecolor="black" if marker == "*" else "white",
            markeredgewidth=0.7, label=label, zorder=6 if marker == "*" else 5,
        )

    ax_l.set_xticks(x)
    ax_l.set_xticklabels([f"ieta={e}\n({r['contract']['summary']['n_events']/1000:.1f}k ev.)" for e, r in zip(etas, regions)],
                         fontweight="bold")
    ax_l.set_ylabel("SP Médio no Holdout ± EP [%] ", fontweight="bold")
    ax_l.set_title("Desempenho no Holdout por Região (v1, 50 anéis)", fontweight="bold")
    ax_l.set_ylim(92.0, 100.0)
    ax_l.grid(True, linestyle=":", alpha=0.5, axis="y")
    ax_l.legend(loc="lower right", ncol=2, fontsize=8.3, framealpha=0.92)

    # Right panel: Calibrated VU13P LUTs (8-bit vs confirmed KKT) vs 2% budget
    lut_8b = [float(r["repro"]["extra_config"]["hardware_uniform_8bit"]["vu13p_resources"]["LUT"]) / 1000.0 for r in regions]
    lut_kkt = [float(r["repro"]["extra_config"]["hardware_qkeras_kkt"]["vu13p_resources"]["LUT"]) / 1000.0 for r in regions]
    allocs = [r["pes"]["allocation"] for r in regions]
    cap_eff_k = float(regions[0]["kkt"]["vu13p_instance_budget"]["LUT"]) / 1000.0
    frac = float(regions[0]["kkt"].get("instance_fraction", 0.02))
    cap_nom_k = frac * 1_728_000.0 / 1000.0

    w = 0.36
    b1 = ax_r.bar(x - w / 2, lut_8b, w, color="#9e9e9e", alpha=0.82, label="8-bit uniforme (8-8-8)")
    bar_colors = ["#1b9e77" if a != "8-8-8" else "#c0392b" for a in allocs]
    b2 = ax_r.bar(x + w / 2, lut_kkt, w, color=bar_colors, alpha=0.88, label="Confirmada (CV): KKT viável / fallback")
    ax_r.axhline(cap_eff_k, color="#b22222", lw=2.0, ls="-", label=f"Teto efetivo {frac*100:.0f}% ({cap_eff_k:.1f}k LUT)")
    ax_r.axhline(cap_nom_k, color="#b22222", lw=1.3, ls=":", label=f"Teto nominal {frac*100:.0f}% ({cap_nom_k:.1f}k LUT)")

    for bar in b1:
        h = bar.get_height()
        ax_r.text(bar.get_x() + bar.get_width() / 2, h + 1.0, f"{h:.1f}k", ha="center", va="bottom", fontsize=8.3)

    for idx_b, bar in enumerate(b2):
        h = bar.get_height()
        red = (1.0 - h / max(lut_8b[idx_b], 1e-9)) * 100.0
        tag = f"{allocs[idx_b]}\n{h:.1f}k" + (f" (−{red:.0f}%)" if red > 1.0 else "")
        y_pos = h - 2.2 if red > 1.0 and h > 15.0 else h + 1.0
        va_align = "top" if red > 1.0 and h > 15.0 else "bottom"
        txt_col = "white" if red > 1.0 and h > 15.0 else ("#0e6b4f" if red > 1.0 else "#7b1d1d")
        if red > 1.0 and h <= 15.0:
            tag = f"{allocs[idx_b]}\n{h:.1f}k\n(−{red:.0f}%)"
        else:
            tag = f"{allocs[idx_b]}\n{h:.1f}k\n(−{red:.0f}%)" if red > 1.0 else f"{allocs[idx_b]}\n{h:.1f}k"
        ax_r.text(bar.get_x() + bar.get_width() / 2, y_pos, tag, ha="center", va=va_align,
                  fontsize=7.8, fontweight="bold", color=txt_col)

    ax_r.set_xticks(x)
    ax_r.set_xticklabels([f"ieta={e}" for e in etas], fontweight="bold")
    ax_r.set_ylabel("Consumo Calibrado na VU13P [kLUT]", fontweight="bold")
    ax_r.set_title("Compressão de Hardware KKT por Região (Teto 2% VU13P)", fontweight="bold")
    ax_r.set_ylim(0, max(max(lut_8b), max(lut_kkt)) * 1.36)
    ax_r.grid(True, linestyle=":", alpha=0.5, axis="y")
    ax_r.legend(loc="upper right", fontsize=8.2, framealpha=0.92)

    fig.suptitle("Generalização na Versão Operacional v1 (50 anéis) em IET = 5, IETA = 0..4",
                 fontsize=13, fontweight="bold", y=1.01)
    plt.tight_layout()
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def copy_v1_ieta0_figures() -> None:
    """Copies verified iet=5, ieta=0, v1 plots into presentation/figs/."""
    FIGS_DIR.mkdir(parents=True, exist_ok=True)
    kkt_plots = RESULTS_ROOT / "QCNN1D_KKT" / "iet5" / "ieta0" / "v1" / "plots"
    pes_v1_plots = RESULTS_ROOT / "PES_Ringer" / "iet5" / "ieta0" / "v1" / "plots"
    pes_v0_plots = RESULTS_ROOT / "PES_Ringer" / "iet5" / "ieta0" / "v0" / "plots"

    sources = [
        kkt_plots / "rings_profile_v1.png",
        kkt_plots / "vu13p_resource_utilization.png",
        pes_v1_plots / "ring_census_v1.png",
        pes_v1_plots / "covariance_conditioning_v1.png",
        pes_v0_plots / "representations_50d.png",
        pes_v1_plots / "roc_theory_vs_empirical.png",
        pes_v1_plots / "holdout_detectors_sp.png",
        pes_v1_plots / "holdout_sp_uncertainty.png",
        pes_v1_plots / "paired_fa_differences.png",
    ]
    for src in sources:
        if not src.is_file():
            raise FileNotFoundError(f"Expected plot missing: {src}")
        shutil.copy2(src, FIGS_DIR / src.name)
        print(f"Copied {src.name}")


def main() -> None:
    regions = [_load_region_data(eta) for eta in range(5)]
    copy_v1_ieta0_figures()

    reg0 = regions[0]
    alloc0 = reg0["pes"]["allocation"]
    pes_se0 = float(reg0["pes"]["sp_holdout_pct"][f"CNN1D KKT {alloc0}"]["se_total_pp"])
    sp_panel_path = FIGS_DIR / "sp_constrained_optimization_v1.png"
    plot_sp_constrained_optimization_panels(
        reg0["kkt"],
        save_path=str(sp_panel_path),
        title_prefix="IET=5, IETA=0, v1 (50 anéis)",
        pes_sigma_sp_pp=pes_se0,
        show=False,
    )
    print(f"Generated {sp_panel_path.name}")

    multi_path = FIGS_DIR / "v1_multi_ieta_summary.png"
    generate_multi_ieta_summary_figure(regions, multi_path)
    print(f"Generated {multi_path.name}")


if __name__ == "__main__":
    main()
