"""Internal REML post-fit state synchronization helpers."""

from __future__ import annotations

import numpy as np

from superglm.group_matrix import (
    DiscretizedSplineCategoricalGroupMatrix,
    DiscretizedSSPGroupMatrix,
    SparseSSPGroupMatrix,
    SplineCategoricalGroupMatrix,
)

_SSP_LIKE = (
    SparseSSPGroupMatrix
    | SplineCategoricalGroupMatrix
    | DiscretizedSplineCategoricalGroupMatrix
    | DiscretizedSSPGroupMatrix
)


def update_reml_r_inv(model, reml_groups, lambdas) -> None:
    """Update spec R_inv for predict/reconstruct after REML convergence."""
    from superglm.model.report_ops import feature_groups

    for _, g in reml_groups:
        spec = model._specs.get(g.feature_name)
        if spec is not None and hasattr(spec, "set_reparametrisation"):
            fgroups = feature_groups(model, g.feature_name)
            r_inv_parts = []
            for fg in fgroups:
                fg_idx = next(i for i, gg in enumerate(model._groups) if gg.name == fg.name)
                fg_gm = model._dm.group_matrices[fg_idx]
                # Ordered free-level columns carry no SSP reparametrisation regardless of storage.
                if isinstance(fg_gm, _SSP_LIKE) and fg.subgroup_type != "special":
                    r_inv_parts.append(fg_gm.R_inv)
            if r_inv_parts:
                spec.set_reparametrisation(
                    np.hstack(r_inv_parts) if len(r_inv_parts) > 1 else r_inv_parts[0]
                )

    for iname in model._interaction_order:
        ispec = model._interaction_specs[iname]
        if not hasattr(ispec, "set_reparametrisation"):
            continue
        fgroups = feature_groups(model, iname)

        def _has_lambda(fg):
            if fg.name in lambdas:
                return True
            return any(k.startswith(f"{fg.name}:") for k in lambdas)

        if not any(_has_lambda(fg) for fg in fgroups):
            continue
        if len(fgroups) > 1:
            if any(fg.subgroup_type is not None for fg in fgroups):
                r_inv_parts = []
                for fg in fgroups:
                    fg_idx = next(i for i, gg in enumerate(model._groups) if gg.name == fg.name)
                    fg_gm = model._dm.group_matrices[fg_idx]
                    if isinstance(fg_gm, _SSP_LIKE):
                        r_inv_parts.append(fg_gm.R_inv)
                if r_inv_parts:
                    ispec.set_reparametrisation(np.hstack(r_inv_parts))
            else:
                # Keyed by the level the group was built for, the key score()
                # looks up.
                r_inv_dict = {}
                for fg in fgroups:
                    fg_idx = next(i for i, gg in enumerate(model._groups) if gg.name == fg.name)
                    fg_gm = model._dm.group_matrices[fg_idx]
                    if isinstance(fg_gm, _SSP_LIKE):
                        r_inv_dict[fg.level] = fg_gm.R_inv
                if r_inv_dict:
                    ispec.set_reparametrisation(r_inv_dict)
        else:
            fg = fgroups[0]
            fg_idx = next(i for i, gg in enumerate(model._groups) if gg.name == fg.name)
            fg_gm = model._dm.group_matrices[fg_idx]
            if isinstance(fg_gm, _SSP_LIKE):
                ispec.set_reparametrisation(fg_gm.R_inv)
