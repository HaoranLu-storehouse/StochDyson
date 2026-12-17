# Production momentum grid and case names for the Tully scans
#
# Record which fixed and adaptive PP400 configurations supply the plotted scattering
# probabilities.

"""Authoritative publication momentum grids; no physical-kernel settings."""
MODEL_MOMENTA = {
    'tully1': tuple(range(2, 51)),
    'tully2': tuple(range(2, 51)),
    'tully3': tuple(range(2, 51)),
}
POINT_COUNT = sum(map(len, MODEL_MOMENTA.values()))
ACCURACY_P_MIN_EXCLUSIVE=4
ACCURACY_TARGET=0.001
TULLY3_ACCURACY_DT=0.1

# Construct the archive-compatible identifier for a Tully scan point and numerical method.
# model — Tully model identifier, one of tully1, tully2, or tully3.
# p — Incident mean momentum in atomic units for a selected scan point.
# method — Solver or output-series label used for the selected case.
def selected_case_name(model,p,method):
    prefix=''
    if method=='poisson':
        prefix='bounded_'
        if model=='tully3' and p>ACCURACY_P_MIN_EXCLUSIVE:
            prefix=f'bounded_h{round(TULLY3_ACCURACY_DT*1000):04d}_'
    return f'{prefix}{model}_p{p:02d}_{method}'

# Return the PP400 settings selected for a production scan point.
# model — Tully model identifier, one of tully1, tully2, or tully3.
# p — Incident mean momentum in atomic units for a selected scan point.
def production_poisson_options(model,p):
    options=dict(name=selected_case_name(model,p,'poisson'))
    if model=='tully3' and p>ACCURACY_P_MIN_EXCLUSIVE:
        options.update(algorithm_overrides=dict(dt_min=TULLY3_ACCURACY_DT,dt_max=TULLY3_ACCURACY_DT),
                       accuracy_profile=f'fixed_dt_{TULLY3_ACCURACY_DT}_Nhi400')
    return options
