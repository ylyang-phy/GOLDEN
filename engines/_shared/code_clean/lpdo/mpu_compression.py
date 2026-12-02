"""Public finite-bond MPU compressor with explicit optimizer selection.

The default alternates exact local polar gate updates with two-site ALS.
The historical joint Cayley L-BFGS optimizer is selectable with
``optimizer='lbfgs'``; its original low-level entry point remains unchanged.
This dispatcher uses brick-wall circuit order for both optimizers unless the
caller explicitly supplies ``active_bonds``.
"""
from __future__ import annotations

from .isometry_global_mpu import fit_global_mpu as fit_lbfgs
from .mpu_layout import MPU_LAYOUTS, bonds_for_layout, brickwall_layers


MPU_OPTIMIZERS = ('polar', 'lbfgs')
MPU_ALGORITHMS = {
    'polar': 'global_mpu_alternating_polar_two_site_als_v1',
    'lbfgs': 'global_mpu_finite_bond_two_site_inner_als_v1',
}


def fit_mpu(source, *, optimizer='polar', layout='brickwall', polar_sweeps=None,
            polar_als_sweeps=None, alternate_circuit_rows=False,
            circuit_row_swap_interval=1, **kwargs):
    """Fit a fixed-source purification and return candidate, circuit, diagnostics.

    Common controls are forwarded to the selected numerical kernel. For polar
    callers migrating from the old interface, ``iterations`` and
    ``inner_sweeps`` alias the polar pass count and ALS sweeps per pass. Supply
    either the alias or its explicit polar control, never both. L-BFGS-specific
    chart/alignment controls are rejected for polar rather than silently ignored.
    """
    if optimizer not in MPU_OPTIMIZERS:
        raise ValueError(f'optimizer must be one of {MPU_OPTIMIZERS}')
    expected_bonds = bonds_for_layout(len(source), layout)
    if kwargs.get('active_bonds') is None:
        kwargs['active_bonds'] = expected_bonds
    kwargs['active_bonds'] = list(kwargs['active_bonds'])
    selected_layout = layout if kwargs['active_bonds'] == expected_bonds else 'explicit'
    if optimizer == 'lbfgs':
        if alternate_circuit_rows or circuit_row_swap_interval != 1:
            raise ValueError('Circuit row alternation is only implemented for polar optimization')
        if polar_sweeps is not None or polar_als_sweeps is not None:
            raise ValueError('Polar sweep controls cannot be used with optimizer=lbfgs')
        result, circuit, info = fit_lbfgs(source, **kwargs)
    else:
        from .isometry_alternating_polar import fit_alternating_polar

        for old, new, value in (('iterations', 'polar_sweeps', polar_sweeps),
                                ('inner_sweeps', 'polar_als_sweeps', polar_als_sweeps)):
            if old in kwargs and value is not None:
                raise ValueError(f'Supply {new} or its legacy alias {old}, not both')
        sweeps = kwargs.pop('iterations', 200) if polar_sweeps is None else polar_sweeps
        als_sweeps = kwargs.pop('inner_sweeps', 1) if polar_als_sweeps is None else polar_als_sweeps
        compatible = dict(mode=('variational_als', 'alternating_polar'),
                          initial_guess=('single_site_svd',), outer_rounds=(1,),
                          inner_update_sites=(2,), gradient_backend=('mpo',))
        for key, allowed in compatible.items():
            if key in kwargs and kwargs.pop(key) not in allowed:
                raise ValueError(f'Polar compression requires {key} in {allowed}')
        common = {'max_spatial', 'max_kraus', 'depth', 'max_evaluations',
                  'tolerance', 'inner_tolerance', 'initial', 'initial_circuit',
                  'seed', 'active_bonds', 'max_auxiliary_bond',
                  'max_workspace_bytes', 'progress', 'svd_driver', 'stationarity_policy',
                  'plateau_window', 'plateau_relative_tolerance'}
        unsupported = set(kwargs) - common
        if unsupported:
            raise ValueError('Unsupported polar controls: ' + ', '.join(sorted(unsupported)))
        result, circuit, info = fit_alternating_polar(
            source, sweeps=sweeps, als_sweeps=als_sweeps,
            alternate_circuit_rows=alternate_circuit_rows,
            circuit_row_swap_interval=circuit_row_swap_interval, **kwargs)
    if info.get('optimizer') != optimizer and 'optimizer' in info:
        info['optimizer_implementation'] = info['optimizer']
    info['optimizer'] = optimizer
    info['selected_optimizer'] = optimizer
    info['production_algorithm'] = MPU_ALGORITHMS[optimizer]
    info['mpu_layout'] = selected_layout
    info['mpu_depth'] = kwargs.get('depth', 1)
    if selected_layout == 'brickwall':
        layers = brickwall_layers(len(source)) * info['mpu_depth']
        info['circuit_parallel_layers'] = layers
        info['circuit_parallel_depth'] = len(layers)
    if alternate_circuit_rows:
        info['production_algorithm'] = 'global_mpu_alternating_polar_circuit_rows_v1'
        info['mpu_layout'] = 'brickwall_alternating_rows'
        layers = brickwall_layers(len(source))
        if circuit.bonds[0] % 2:
            layers.reverse()
        info['circuit_parallel_layers'] = layers
        info['circuit_parallel_depth'] = len(layers)
    return result, circuit, info
