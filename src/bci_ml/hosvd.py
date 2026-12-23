from numbers import Integral
from typing import List, NamedTuple, Optional, Sequence, Union

import torch

__all__ = [
    "HOSVDResult",
    "hosvd",
    "unfold",
    "fold",
    "mode_dot",
    "multi_mode_dot",
    "tucker_to_tensor",
]

Rank = Union[None, int, Sequence[Optional[int]]]

def unfold(tensor: torch.Tensor, mode: int) -> torch.Tensor:
    return torch.movedim(tensor, mode, 0).reshape(tensor.shape[mode], -1)


def fold(matrix: torch.Tensor, mode: int, shape: Sequence[int]) -> torch.Tensor:
    shape = list(shape)
    moved_shape = [shape[mode]] + shape[:mode] + shape[mode + 1:]
    return torch.movedim(matrix.reshape(moved_shape), 0, mode)


def mode_dot(tensor: torch.Tensor, matrix: torch.Tensor, mode: int) -> torch.Tensor:
    result = torch.tensordot(matrix, tensor, dims=([1], [mode]))
    return torch.movedim(result, 0, mode)


def multi_mode_dot(
    tensor: torch.Tensor,
    matrices: Sequence[torch.Tensor],
    modes: Optional[Sequence[int]] = None,
) -> torch.Tensor:
    if modes is None:
        modes = range(len(matrices))
    for matrix, mode in zip(matrices, modes):
        tensor = mode_dot(tensor, matrix, mode)
    return tensor


def tucker_to_tensor(core: torch.Tensor, factors: Sequence[torch.Tensor]) -> torch.Tensor:
    return multi_mode_dot(core, factors)

class HOSVDResult(NamedTuple):
    core: torch.Tensor
    factors: List[torch.Tensor]
    singular_values: List[torch.Tensor]

    def to_tensor(self) -> torch.Tensor:
        return tucker_to_tensor(self.core, self.factors)


def _conj_t(matrix: torch.Tensor) -> torch.Tensor:
    return matrix.conj().transpose(-2, -1)


def _left_singular(matrix: torch.Tensor, svd_method: str):
    if svd_method == "svd":
        u, s, _ = torch.linalg.svd(matrix, full_matrices=False)
        return u, s

    evals, evecs = torch.linalg.eigh(matrix @ _conj_t(matrix))
    k = min(matrix.shape)
    evals = evals.flip(-1)[:k]
    u = evecs.flip(-1)[:, :k]
    return u, evals.clamp_min(0).sqrt()


def _fix_signs(u: torch.Tensor) -> torch.Tensor:
    idx = u.abs().argmax(dim=0)
    pivots = u[idx, torch.arange(u.shape[1], device=u.device)]
    return u * torch.sgn(pivots).conj()


def _normalize_rank(rank: Rank, shape: torch.Size) -> List[int]:
    ndim = len(shape)
    if rank is None:
        return list(shape)
    if isinstance(rank, Integral):
        rank = [rank] * ndim
    rank = list(rank)
    if len(rank) != ndim:
        raise ValueError(
            f"rank must have one entry per mode ({ndim}), got {len(rank)}"
        )
    result = []
    for n, (r, dim) in enumerate(zip(rank, shape)):
        if r is None:
            r = dim
        if isinstance(r, bool) or not isinstance(r, Integral):
            raise TypeError(f"rank[{n}] must be an int or None, got {r!r}")
        if not 1 <= r <= dim:
            raise ValueError(f"rank[{n}]={r} must be in [1, {dim}]")
        result.append(int(r))
    return result


def hosvd(
    tensor: torch.Tensor,
    rank: Rank = None,
    *,
    method: str = "st",
    svd_method: str = "svd",
    mode_order: Optional[Sequence[int]] = None,
    fix_signs: bool = True,
) -> HOSVDResult:
    if not isinstance(tensor, torch.Tensor):
        tensor = torch.as_tensor(tensor)
    if not (tensor.is_floating_point() or tensor.is_complex()):
        raise TypeError(
            f"tensor must be floating point or complex, got {tensor.dtype}"
        )
    if tensor.ndim == 0:
        raise ValueError("tensor must have at least one dimension")
    if method not in ("st", "classic"):
        raise ValueError(f"method must be 'st' or 'classic', got {method!r}")
    if svd_method not in ("svd", "gram"):
        raise ValueError(f"svd_method must be 'svd' or 'gram', got {svd_method!r}")

    ndim = tensor.ndim
    ranks = _normalize_rank(rank, tensor.shape)

    if mode_order is None:
        mode_order = list(range(ndim))
    else:
        mode_order = [int(m) for m in mode_order]
        if sorted(mode_order) != list(range(ndim)):
            raise ValueError(
                f"mode_order must be a permutation of 0..{ndim - 1}, got {mode_order}"
            )

    factors: List[Optional[torch.Tensor]] = [None] * ndim
    singular_values: List[Optional[torch.Tensor]] = [None] * ndim
    core = tensor

    for n in mode_order:
        source = core if method == "st" else tensor
        u, s = _left_singular(unfold(source, n), svd_method)
        u = u[:, :ranks[n]]
        if fix_signs:
            u = _fix_signs(u)
        factors[n] = u
        singular_values[n] = s
        if method == "st":
            core = mode_dot(core, _conj_t(u), n)

    if method == "classic":
        core = multi_mode_dot(tensor, [_conj_t(u) for u in factors])

    return HOSVDResult(core, factors, singular_values)
