import pytest
import torch

from bci_ml.hosvd import (
    fold,
    hosvd,
    mode_dot,
    tucker_to_tensor,
    unfold,
)

METHODS = ["st", "classic"]
SVD_METHODS = ["svd", "gram"]


@pytest.fixture
def x():
    g = torch.Generator().manual_seed(0)
    return torch.randn(6, 7, 8, generator=g, dtype=torch.float64)


def _assert_orthonormal(u):
    eye = torch.eye(u.shape[1], dtype=u.dtype)
    torch.testing.assert_close(u.conj().T @ u, eye, atol=1e-8, rtol=0)


def test_unfold_fold_roundtrip(x):
    for mode in range(x.ndim):
        m = unfold(x, mode)
        assert m.shape == (x.shape[mode], x.numel() // x.shape[mode])
        torch.testing.assert_close(fold(m, mode, x.shape), x)


def test_mode_dot_matches_einsum(x):
    a = torch.randn(3, 7, dtype=x.dtype)
    torch.testing.assert_close(mode_dot(x, a, 1), torch.einsum("ijk,rj->irk", x, a))


@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize("svd_method", SVD_METHODS)
def test_full_rank_is_exact(x, method, svd_method):
    res = hosvd(x, method=method, svd_method=svd_method)
    assert res.core.shape == x.shape
    for u in res.factors:
        _assert_orthonormal(u)
    torch.testing.assert_close(res.to_tensor(), x, atol=1e-8, rtol=0)


@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize("svd_method", SVD_METHODS)
def test_truncation_shapes_and_error_bound(x, method, svd_method):
    rank = (3, 4, 5)
    res = hosvd(x, rank, method=method, svd_method=svd_method)
    assert res.core.shape == rank
    assert [u.shape for u in res.factors] == [(6, 3), (7, 4), (8, 5)]
    for u in res.factors:
        _assert_orthonormal(u)

    # ||T - T_hat||^2 <= sum of discarded squared singular values of the
    # unfoldings of the original tensor (holds for both HOSVD and ST-HOSVD).
    bound = sum(
        (torch.linalg.svdvals(unfold(x, n))[r:] ** 2).sum()
        for n, r in enumerate(rank)
    )
    err = (x - res.to_tensor()).norm() ** 2
    assert err <= bound * (1 + 1e-10)


@pytest.mark.parametrize("method", METHODS)
def test_recovers_exact_low_rank_tensor(method):
    g = torch.Generator().manual_seed(1)
    core = torch.randn(2, 3, 4, generator=g, dtype=torch.float64)
    factors = [
        torch.linalg.qr(torch.randn(d, r, generator=g, dtype=torch.float64))[0]
        for d, r in zip((10, 11, 12), core.shape)
    ]
    x = tucker_to_tensor(core, factors)
    res = hosvd(x, rank=core.shape, method=method)
    torch.testing.assert_close(res.to_tensor(), x, atol=1e-10, rtol=0)


def test_matrix_case_matches_svd():
    g = torch.Generator().manual_seed(2)
    a = torch.randn(5, 3, generator=g, dtype=torch.float64)
    res = hosvd(a)
    s = torch.linalg.svdvals(a)
    # tall matrix: only min(5, 3) left singular vectors exist
    assert res.core.shape == (3, 3)
    torch.testing.assert_close(res.core.abs(), torch.diag(s), atol=1e-10, rtol=0)
    torch.testing.assert_close(res.singular_values[0], s)
    torch.testing.assert_close(res.to_tensor(), a)


def test_st_and_classic_agree_without_truncation(x):
    st = hosvd(x, method="st")
    classic = hosvd(x, method="classic")
    for u_st, u_cl in zip(st.factors, classic.factors):
        torch.testing.assert_close(u_st, u_cl, atol=1e-8, rtol=0)
    torch.testing.assert_close(st.core, classic.core, atol=1e-8, rtol=0)


def test_fix_signs_makes_methods_consistent(x):
    a = hosvd(x, (3, 3, 3), svd_method="svd")
    b = hosvd(x, (3, 3, 3), svd_method="gram")
    for ua, ub in zip(a.factors, b.factors):
        torch.testing.assert_close(ua, ub, atol=1e-6, rtol=0)


def test_rank_forms(x):
    assert hosvd(x, 3).core.shape == (3, 3, 3)
    assert hosvd(x, (None, 2, None)).core.shape == (6, 2, 8)
    assert hosvd(x, torch.Size([2, 2, 2])).core.shape == (2, 2, 2)


def test_mode_order(x):
    rank = (2, 3, 4)
    a = hosvd(x, rank, mode_order=[2, 0, 1])
    assert a.core.shape == rank
    with pytest.raises(ValueError):
        hosvd(x, rank, mode_order=[0, 0, 1])


def test_complex_input():
    g = torch.Generator().manual_seed(3)
    x = torch.randn(4, 5, 6, generator=g, dtype=torch.complex128)
    res = hosvd(x)
    for u in res.factors:
        _assert_orthonormal(u)
    torch.testing.assert_close(res.to_tensor(), x, atol=1e-8, rtol=0)


@pytest.mark.parametrize(
    "rank, exc",
    [
        ((2, 2), ValueError),          # wrong length
        ((0, 2, 2), ValueError),       # too small
        ((7, 2, 2), ValueError),       # larger than dim
        ((2.5, 2, 2), TypeError),      # not an int
    ],
)
def test_invalid_rank(x, rank, exc):
    with pytest.raises(exc):
        hosvd(x, rank)


def test_invalid_args(x):
    with pytest.raises(TypeError):
        hosvd(torch.ones(3, 3, dtype=torch.int64))
    with pytest.raises(ValueError):
        hosvd(x, method="foo")
    with pytest.raises(ValueError):
        hosvd(x, svd_method="foo")
