"""PES: SP helpers, data loading/splitting identical to notebook 01, and the optimization adapter."""

import os

os.environ["TF_USE_LEGACY_KERAS"] = "1"
import numpy as np
import pandas as pd
import pytest
from sklearn.model_selection import StratifiedKFold, train_test_split

from src.pes import data as pes_data
from src.pes.artifacts import allocation_label, load_optimization_artifacts, pes_export_dirs
from src.pes.sp import sp_at_threshold, sp_index, sp_knee, sp_train_test


# ----------------------------------------------------------------------------- SP
def test_sp_index_formula():
    pd_, fa = 0.98, 0.04
    expected = np.sqrt(np.sqrt(pd_ * (1 - fa)) * 0.5 * (pd_ + 1 - fa))
    assert sp_index(pd_, fa) == pytest.approx(expected)
    assert sp_index(1.0, 0.0) == pytest.approx(1.0)


def test_sp_helpers_match_src_metrics():
    from src.metrics import compute_sp_with_threshold, sp_at_threshold as sp_at_threshold_ref

    rng = np.random.default_rng(1)
    y = np.r_[np.ones(3000), np.zeros(3000)]
    s = rng.normal(size=6000) + 1.2 * y
    sp, pd_, fa, thr = sp_knee(y, s)
    ref = compute_sp_with_threshold(y, s)
    assert (sp, pd_, fa, thr) == pytest.approx(ref[:4])
    assert sp_at_threshold(y, s, 0.3) == pytest.approx(sp_at_threshold_ref(y, s, 0.3))


def test_sp_train_test_uses_training_threshold():
    rng = np.random.default_rng(2)
    y = np.r_[np.ones(2000), np.zeros(2000)]
    s = rng.normal(size=4000) + y
    out = sp_train_test(y, s, y, s + 0.5)  # shifted test scores: same threshold, more accepted events
    assert out["threshold"] == pytest.approx(sp_knee(y, s)[3])
    assert out["pd_test"] > out["pd_train"] and out["fa_test"] > out["fa_train"]


# ----------------------------------------------------------------------------- data
def test_v2_indices_in_v0_follow_the_layer_structure():
    idx = pes_data.version_indices_in_v0(2)
    expected = np.r_[0, 1, np.arange(8, 24), 72, 73, 80, 81, 88, 92, 96]
    np.testing.assert_array_equal(idx, expected)
    layers = pes_data.ring_layers(2)
    assert len(layers) == 25 and list(layers[:2]) == ["PS", "PS"] and (layers == "EM1").sum() == 16
    assert pes_data.layer_boundaries(2)[1] == ("EM1", 2, 18)
    assert len(pes_data.ring_layers(0)) == 100


def test_split_indices_match_train_test_split_on_the_rows():
    rng = np.random.default_rng(3)
    X = rng.normal(size=(500, 4))
    y = np.r_[np.ones(250), np.zeros(250)]
    X_dev, X_ho, y_dev, y_ho = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)
    idx_dev, idx_ho = pes_data.split_indices(y)
    np.testing.assert_array_equal(X[idx_dev], X_dev)
    np.testing.assert_array_equal(X[idx_ho], X_ho)
    folds = pes_data.dev_folds(y_dev)
    ref = list(StratifiedKFold(n_splits=5, shuffle=True, random_state=42).split(X_dev, y_dev))
    for (a_tr, a_va), (b_tr, b_va) in zip(folds, ref):
        np.testing.assert_array_equal(a_tr, b_tr)
        np.testing.assert_array_equal(a_va, b_va)


def test_region_v2_float32_view_equals_notebook_01():
    from src.metrics import norm1, slice_rings_by_version

    rng = np.random.default_rng(4)
    sig = rng.gamma(2.0, 1.0, size=(300, 100)).astype(np.float32)
    bkg = rng.gamma(1.5, 1.0, size=(340, 100)).astype(np.float32)
    region = pes_data.build_region(sig, bkg)

    # Procedure of scripts/generate_notebook.py, section 1
    ns = min(len(sig), len(bkg))
    sig_n = norm1(slice_rings_by_version(sig[:ns], 2)[0])
    bkg_n = norm1(slice_rings_by_version(bkg[:ns], 2)[0])
    X_all = np.vstack([sig_n, bkg_n]).astype(np.float32)
    y_all = np.concatenate([np.ones(ns, dtype=np.float32), np.zeros(ns, dtype=np.float32)])
    X_dev, X_ho, y_dev, y_ho = train_test_split(X_all, y_all, test_size=0.20, stratify=y_all, random_state=42)

    split = region.split(2, dtype=np.float32)
    np.testing.assert_array_equal(split["X_dev"], X_dev)
    np.testing.assert_array_equal(split["X_holdout"], X_ho)
    np.testing.assert_array_equal(split["y_holdout"], y_ho)
    # float64 view: same events, rows on the simplex to double precision
    X64 = region.rings(2)
    assert X64.dtype == np.float64 and np.max(np.abs(X64.sum(axis=1) - 1)) < 1e-12
    np.testing.assert_allclose(X64[region.idx_dev], X_dev, rtol=1e-6)


def test_load_region_reads_the_hdf_like_notebook_01(tmp_path):
    pytest.importorskip("tables")
    rng = np.random.default_rng(5)
    n_sig, n_bkg = 60, 45
    rings = rng.gamma(2.0, 1.0, size=(n_sig + n_bkg, 100))
    cols = [f"trig_L2_cl_ring_{i}" for i in range(100)]
    df = pd.DataFrame(rings, columns=cols)
    df["target"] = np.r_[np.ones(n_sig), np.zeros(n_bkg)].astype(int)
    df = df[list(reversed(cols)) + ["target"]]  # columns out of order on purpose
    df.to_hdf(tmp_path / "pfx.et5_eta0.h5", key="data")

    region = pes_data.load_region(str(tmp_path), dataset_prefix="pfx", iet=5, ieta=0)
    assert region.summary()["n_events"] == 2 * n_bkg
    np.testing.assert_allclose(region.raw[0], rings[0])  # first electron, rings in numeric order
    np.testing.assert_allclose(region.raw[n_bkg], rings[n_sig])  # first jet


def test_real_region_sizes():
    path = pes_data.region_file(pes_data.default_data_dir(), pes_data.DEFAULT_DATASET_PREFIX, 5, 0)
    if not os.path.isfile(path):
        pytest.skip("Ringer dataset not available (set RINGER_DATA_DIR)")
    summary = pes_data.load_region().summary()
    assert summary["n_events"] == 77126
    assert summary["n_holdout"] == 15426
    assert summary["n_holdout_electrons"] == 7713


# ----------------------------------------------------------------------------- artifacts
def test_optimization_artifacts_of_the_committed_run():
    art = load_optimization_artifacts(version=2)
    assert art.cv_confirmed
    assert art.w_bits == {"conv1d_1": 5, "dense_1": 3, "output_dense": 6}
    assert art.allocation_label == "5-3-6"
    assert art.a_bits == {"conv1d_1": 8, "dense_1": 8} and art.input_bits == 8
    assert art.reference_w_bits == {"conv1d_1": 8, "dense_1": 8, "output_dense": 8}
    assert art.seed == 42
    assert len(art.paired_cv) == 5 and "sp_holdout_kkt" in art.paired_cv.columns


def test_allocation_label_and_pes_dirs(tmp_path):
    assert allocation_label({"output_dense": 8, "conv1d_1": 2, "dense_1": 5}) == "2-5-8"
    dirs = pes_export_dirs(2, results_root=str(tmp_path))
    assert dirs.base_dir.endswith(os.path.join("PES_Ringer", "iet5", "ieta0", "v2"))
    assert os.path.isdir(dirs.plots_dir) and os.path.isdir(dirs.metadata_dir)
    assert "QCNN1D_KKT" not in dirs.base_dir
