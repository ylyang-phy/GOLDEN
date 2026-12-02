"""Rebuild the first cooling benchmark from bundled data; no GPU required."""
import json
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'style'))   # figure_style.py
from figure_style import save_figure, this_work_style, COOLING_COLORS, DENSITY_MPO_COLORS
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
from matplotlib.cm import ScalarMappable
from matplotlib.lines import Line2D
from matplotlib.ticker import NullFormatter, ScalarFormatter
import numpy as np

DENSITY_MPO_MARKERS = {}   # per bond dimension; cooling.py sets them for Fig. 4 (default: squares)
DENSITY_MPO_OPEN = False   # open (hollow) density-MPO markers; cooling.py sets it for Fig. 4

ROOT = Path(__file__).resolve().parents[2]


import os
DATA=Path(__file__).resolve().parent/'free_fermion'
OUTPUT=Path(os.environ.get('GOLDEN_FIGURE_OUTPUT',Path(__file__).resolve().parents[2]/'outputs/figures'))
OUTPUT.mkdir(parents=True,exist_ok=True)

def backward_channel_view(data):
    """Keep the initial state and backward channels without changing saved data."""
    def select(records):
        return [r for r in records if r['channel_index'] % 2 == 0]

    view = dict(data)
    for key in ('exact_endpoints', 'exact_steps'):
        view[key] = select(data[key])
    for family in ('cases', 'density_mpo_cases'):
        view[family] = [dict(case, **{
            key: select(case[key])
            for key in ('endpoints', 'evolution', 'partial_evolution') if key in case
        }) for case in data[family]]
    return view


def channel_end_observations(records, endpoints):
    """Select final evolution measurements for completed channels only."""
    completed = {(r['channel_index'], r['step']) for r in endpoints
                 if r['channel_index'] > 0}
    return [r for r in records if (r['channel_index'], r['step']) in completed]


def evolution_groups(case, endpoints_only):
    if endpoints_only:
        return [channel_end_observations(case['evolution'], case['endpoints'])]
    # Each fresh-bath channel has its own joint entropy.
    return [[r for r in case['evolution'] if r['channel_index'] == channel]
            for channel in sorted({r['channel_index'] for r in case['evolution']})]


def plot_compression_entropy(ax, case, value, color, linestyle, marker='o',
                             linewidth=.45, zorder=2, before_key='joint_entropy', after_only=False,
                             open_markers=False):
    """Selected physical entropy before tracing and after compression."""
    if after_only:
        rows = case['endpoints']
        ax.plot([r['paired_round'] for r in rows],
                [value(r, 'entropy') for r in rows],
                color=color, ls=linestyle, lw=linewidth, zorder=zorder)
        # Odd channels are forward (open); even channels backward (filled).
        for parity in (0, 1):
            selected = [r for r in rows if r['channel_index'] % 2 == parity]
            ax.plot([r['paired_round'] for r in selected],
                    [value(r, 'entropy') for r in selected],
                    color=color, ls='none', marker=marker, ms=1.8, mew=.35,
                    mfc='none' if open_markers else (color if parity == 0 else 'white'), zorder=zorder+.1)
        return
    before = channel_end_observations(case['evolution'], case['endpoints'])
    after = case['endpoints']
    assert [r['channel_index'] for r in before] == [r['channel_index'] for r in after[1:]]
    # A fresh vacuum contributes zero entropy: after reset S2(SB) = S2(S).
    x, y = [after[0]['paired_round']], [value(after[0], 'entropy')]
    for pre, post in zip(before, after[1:]):
        x.extend([pre['paired_round'], post['paired_round']])
        y.extend([value(pre, before_key), value(post, 'entropy')])
    ax.plot(x, y, color=color, ls=linestyle, lw=linewidth, zorder=zorder)
    # Keep both endpoint markers visible when the two stages coincide.
    ax.plot([r['paired_round'] for r in before], [value(r, before_key) for r in before],
            color=color, ls='none', marker=marker, ms=3.8, mew=.65,
            mfc='white', zorder=zorder+.1)
    ax.plot([r['paired_round'] for r in after], [value(r, 'entropy') for r in after],
            color=color, ls='none', marker=marker, ms=1.8, mew=.35,
            mfc=color, zorder=zorder+.2)


def ground_energy_density(settings):
    """Exact open-chain XX ground energy: fill negative hopping eigenmodes."""
    assert settings['jx'] == settings['jy'] and settings['jz'] == 0
    assert all(settings[key] == 0 for key in ('hx', 'hy', 'hz'))
    n, coupling = settings['L'], settings['jx']
    energies = 4 * coupling * np.cos(np.pi * np.arange(1, n + 1) / (n + 1))
    return float(energies[energies < 0].sum() / n)


def ground_zz_correlations(settings, distances):
    """Raw ZZ in the half-filled, finite open XX-chain ground state."""
    assert settings['jx'] == settings['jy'] and settings['jz'] == 0
    assert all(settings[key] == 0 for key in ('hx', 'hy', 'hz'))
    n, coupling = settings['L'], settings['jx']
    assert n % 2 == 0 and coupling != 0  # Unique half-filled ground state.
    sites, modes = np.arange(1, n + 1), np.arange(1, n + 1)
    energies = 4 * coupling * np.cos(np.pi * modes / (n + 1))
    orbitals = np.sqrt(2 / (n + 1)) * np.sin(np.pi * np.outer(sites, modes) / (n + 1))
    occupied = orbitals[:, energies < 0]
    correlation = occupied @ occupied.T
    center = (n - 1) // 2
    distances = np.asarray(distances, dtype=int)
    assert np.all((distances > 0) & (center + distances < n))
    # Half filling gives <Z_i>=0; Wick's theorem gives ZZ=-4|C_ij|^2.
    zz = -4 * np.abs(correlation[center, center + distances])**2
    # Sublattice symmetry makes distinct even-distance correlations exactly zero.
    # Enforce that identity instead of plotting floating-point noise on log axes.
    return np.where(distances % 2 == 0, 0., zz)


def mpo_complex_entropy(record, key='entropy'):
    """Principal complex Renyi-2 diagnostic, in bits, from the saved purity.

    Keep the worker's invalid-entropy flags untouched. For a non-Hermitian
    density MPO this diagnostic need not be a physical entropy.
    """
    measured = record[key]
    purity = complex(measured['purity'], measured.get('purity_imaginary', 0.0))
    return -np.log(purity) / np.log(2.0)


def main(data_path=None, output_stem='fermionic_filter_eq3', layout=None, max_round=10, error_inset=None):
    """layout=(fig, energy_ax, joint_ax, zz_ax, cax) draws into supplied axes, side by side,
    and returns the legend entries instead of saving. max_round limits the main x axes;
    the energy-error inset keeps all rounds."""
    data = json.loads((data_path or DATA/'fermionic_filter_eq3.json').read_text())
    # Keep the local-disentangler comparison in the dedicated appendix figure.
    data = dict(data, cases=[case for case in data['cases']
                            if case.get('compression_method') != 'local_renyi2_disentangler'])
    backward_only = data.get('plot_backward_only', False)
    if backward_only:
        data = backward_channel_view(data)
    large_insets = output_stem == 'fermionic_filter_eq3'
    endpoints_only = data.get('plot_channel_endpoints_only', False)
    compression_entropy = data.get('plot_joint_entropy_compression', False)
    system_entropy = data.get('plot_system_entropy', False)
    after_only = data.get('plot_entropy_after_only', False)
    before_key = 'entropy' if system_entropy else 'joint_entropy'
    plt.rcParams.update({'font.family': 'serif', 'mathtext.fontset': 'cm', 'font.size': 8,
                         'axes.labelsize': 9, 'legend.fontsize': 7, 'axes.linewidth': .6,
                         'lines.linewidth': .65, 'pdf.fonttype': 42})
    # Shorten panel (c) and its colorbar to 75% of their original height.
    # Remove that height from the canvas while preserving other panel sizes
    # and the physical margins and gaps.
    panel_c_scale = .75
    removed_height = .34 * (1 - panel_c_scale)
    height_scale = 1 - removed_height
    # The two additional local-disentangler entries require a third legend
    # row. Add space above the panels, preserving their physical dimensions.
    has_local = any(c.get('compression_method')=='local_renyi2_disentangler'
                    for c in data['cases'])
    if has_local:
        height_scale += .28/6.2

    def panel_rect(rect, *, bottom_panel=False):
        left, bottom, width, height = rect
        if bottom_panel:
            height *= panel_c_scale
        else:
            bottom -= removed_height
        return [left, bottom / height_scale, width, height / height_scale]

    if layout is None:
        fig = plt.figure(figsize=(3.4, 6.2 * height_scale))
        energy_ax = fig.add_axes(panel_rect([.17, .72, .79, .18]))
        joint_ax = fig.add_axes(panel_rect([.17, .52, .79, .16]), sharex=energy_ax)
        zz_ax = fig.add_axes(panel_rect([.17, .075, .64, .34], bottom_panel=True))
    else:
        fig, energy_ax, joint_ax, zz_ax, layout_cax = layout
    error_ax = energy_ax.inset_axes(error_inset or ([.34, .42, .61, .47] if large_insets
                                                    else [.49, .64, .48, .32]))
    exact = data['exact_endpoints']
    x = [r['paired_round'] for r in exact]
    n = data['cases'][0]['settings']['L']
    energy_ax.plot(x, [r['energy']/n for r in exact], color='k', lw=.65,
                   marker='o', ms=1.8, mew=.35,
                   zorder=0, label='Exact (same Trotter steps)')
    for parity in (0, 1):
        selected = [r for r in exact if r['channel_index'] % 2 == parity]
        energy_ax.plot([r['paired_round'] for r in selected],
                       [r['energy']/n for r in selected],
                       color='k', ls='none', marker='o', ms=1.8, mew=.35,
                       mfc='k' if parity == 0 else 'white', zorder=.1)
    ground = ground_energy_density(data['cases'][0]['settings'])
    energy_ax.axhline(ground, color='.55', ls='--', lw=.8, zorder=0)
    if large_insets:
        energy_ax.annotate(r'$E_0/L$', xy=(.2, ground), xytext=(0, -3),
                           textcoords='offset points', color='.4', fontsize=6.5, va='top')
    else:
        energy_ax.text(.2, ground + .035, r'$E_0/L$', color='.4', fontsize=6.5, va='bottom')
    energy_ax.set_ylabel(r'$E/L$')
    for case in data['cases']:
        d = case['settings']['D']
        common = this_work_style(2,'local_disentangler',D=d,color=COOLING_COLORS[d])
        color, style, marker = common['color'],common['linestyle'],common['marker']
        rows = case['endpoints']; xm = np.array([r['paired_round'] for r in rows])
        label = rf"GOLDEN $({case['settings']['D']},{case['settings']['K']})$"
        partial = not case['complete']
        local_disentangler = case.get('compression_method') == 'local_renyi2_disentangler'
        if local_disentangler:
            style, marker = '-.', 'x'
            label = 'Local '+label
        if partial:
            label += ' (partial)'
        values = np.array([r['energy']/n for r in rows])
        energy_ax.plot(xm, values, color=color, ls=style, label=label,
                       marker=marker, ms=2.5, mew=.4, mfc='none', lw=.85)
        for parity in (() if backward_only else (0, 1)):
            mask = np.array([r['channel_index'] % 2 == parity for r in rows])
            energy_ax.plot(xm[mask], values[mask], ls='none', marker=marker, ms=1.8, mew=.35,
                           color=color, mfc=color if parity == 0 else 'white')
        values = np.abs([r['errors']['energy_per_site'] for r in rows[1:]])
        error_ax.semilogy(xm[1:], np.where(values > 0, values, np.nan), color=color,
                          ls=style, marker=marker, ms=1.8, lw=.5, mfc='none', mew=.35)
        if large_insets and not backward_only:
            for parity in (0, 1):
                mask = np.array([r['channel_index'] % 2 == parity for r in rows[1:]])
                error_ax.plot(xm[1:][mask], np.where(values > 0, values, np.nan)[mask],
                              ls='none', marker=marker, ms=1.8, mew=.35,
                              color=color, mfc=color if parity == 0 else 'white')
        if case.get('partial_evolution') and not endpoints_only:
            extension=[rows[-1]]+case['partial_evolution']
            energy_ax.plot([r['paired_round'] for r in extension],[r['energy']/n for r in extension],
                           color=color,ls=style,marker=marker,ms=1.8,mfc='white',mew=.35,lw=.65)
            error_ax.semilogy([r['paired_round'] for r in extension],
                             [abs(r['errors']['energy_per_site']) for r in extension],
                             color=color,ls=style,marker=marker,ms=1.1,mfc='white',lw=.5)
        if compression_entropy:
            plot_compression_entropy(joint_ax, case, lambda r, key: r[key]['renyi2_bits'],
                                     color, style, marker=marker, before_key=before_key, after_only=after_only,
                                     open_markers=True, linewidth=.85)   # as in the energy panel
        else:
            for group in evolution_groups(case, endpoints_only):
                joint_ax.plot([r['paired_round'] for r in group],
                              [r['joint_entropy']['renyi2_bits'] for r in group],
                              color=color, ls=style, marker=marker, ms=1.5, lw=.45)
    if compression_entropy:
        plot_compression_entropy(joint_ax,
                                 dict(evolution=data['exact_steps'], endpoints=data['exact_endpoints']),
                                 lambda r, key: r[key]['renyi2_bits'],
                                 'k', '-', linewidth=.65, zorder=0, before_key=before_key, after_only=after_only)
    else:
        ex = data['exact_steps']
        if endpoints_only:
            ex = channel_end_observations(ex, data['exact_endpoints'])
        joint_ax.plot([r['paired_round'] for r in ex],
                      [r['joint_entropy']['renyi2_bits'] for r in ex], color='k', lw=.45, zorder=0)
    joint_ax.set_ylabel(r'$S_2(\rho_S)$ (bits)' if system_entropy else r'$S_2(\rho_{SB})$ (bits)')
    entropy_inset = joint_ax.inset_axes([.36, .40, .61, .46] if large_insets
                                       else [.49, .51, .48, .33])
    for mpo in data['density_mpo_cases']:
        if mpo['settings']['D'] != 100 and not data.get('plot_all_mpo',False):
            continue
        # Compare completed MPO endpoints at the same stages as the LPDO data.
        points = mpo['endpoints']
        rows = points[1:]
        mpo_marker = DENSITY_MPO_MARKERS.get(mpo['settings']['D'], 's')
        style = dict(color=DENSITY_MPO_COLORS[mpo['settings']['D']], ls='--', marker=mpo_marker, ms=2.2, mew=.4, lw=.65,
                     mfc='none' if DENSITY_MPO_OPEN else None)
        label = rf"Density MPO $\chi={mpo['settings']['D']}$"
        if not mpo['complete']:
            label += " (partial)"
        energy_ax.plot([r['paired_round'] for r in points],
                       [r['energy']/n for r in points], label=label, **style)
        if large_insets:
            for parity in (0, 1):
                selected = [r for r in points if r['channel_index'] % 2 == parity]
                energy_ax.plot([r['paired_round'] for r in selected],
                               [r['energy']/n for r in selected],
                               color=style['color'], ls='none', marker=mpo_marker, ms=2.2, mew=.4,
                               mfc='none' if DENSITY_MPO_OPEN else (style['color'] if parity == 0 else 'white'))
        error_style = dict(style, ms=1.3, mew=.25, lw=.5)
        error_ax.semilogy([r['paired_round'] for r in rows],
                          [abs(r['errors']['energy_per_site']) for r in rows], **error_style)
        if large_insets:
            for parity in (0, 1):
                selected = [r for r in rows if r['channel_index'] % 2 == parity]
                error_ax.plot([r['paired_round'] for r in selected],
                              [abs(r['errors']['energy_per_site']) for r in selected],
                              color=style['color'], ls='none', marker=mpo_marker, ms=1.8, mew=.35,
                              mfc='none' if DENSITY_MPO_OPEN else (style['color'] if parity == 0 else 'white'))
        # Hollow markers identify the active channel before reset/compression.
        if mpo['partial_evolution'] and not endpoints_only:
            partial = [points[-1]] + mpo['partial_evolution']
            partial_style = dict(style, mfc='white')
            energy_ax.plot([r['paired_round'] for r in partial],
                           [r['energy']/n for r in partial], **partial_style)
            error_ax.semilogy([r['paired_round'] for r in partial],
                              [abs(r['errors']['energy_per_site']) for r in partial],
                              **dict(error_style, mfc='white'))
        if compression_entropy:
            plot_compression_entropy(joint_ax, mpo, lambda r, key: mpo_complex_entropy(r, key).real,
                                     style['color'], style['ls'], marker=mpo_marker, before_key=before_key, after_only=after_only,
                                     open_markers=DENSITY_MPO_OPEN, linewidth=style['lw'])
            plot_compression_entropy(entropy_inset, mpo, lambda r, key: mpo_complex_entropy(r, key).imag,
                                     style['color'], style['ls'], marker=mpo_marker, before_key=before_key, after_only=after_only,
                                     open_markers=DENSITY_MPO_OPEN)
        else:
            for group in evolution_groups(mpo, endpoints_only):
                joint_ax.plot([r['paired_round'] for r in group],
                              [mpo_complex_entropy(r, 'joint_entropy').real for r in group],
                              **dict(style, lw=.45))
                entropy_inset.plot([r['paired_round'] for r in group],
                                   [mpo_complex_entropy(r, 'joint_entropy').imag for r in group],
                                   **dict(style, ms=1.3, mew=.25, lw=.5))
    entropy_inset.axhline(0, color='.6', lw=.35, zorder=0)
    entropy_inset.set(xlim=(0, 10), xticks=[0, 5, 10])
    entropy_inset.set_title(r'MPO $\mathrm{Im}\,S_2$ (bits)',
                            fontsize=6.5 if large_insets else 5.5, pad=2)
    entropy_inset.tick_params(labelsize=6 if large_insets else 5, length=2, pad=1)
    entropy_inset.ticklabel_format(axis='y', style='sci', scilimits=(0, 0), useMathText=True)
    entropy_inset.yaxis.get_offset_text().set_fontsize(6 if large_insets else 5)
    entropy_inset.yaxis.set_major_locator(plt.MaxNLocator(3))
    if data.get('plot_all_mpo',False) and not data['density_mpo_cases']:
        entropy_inset.clear()
        entropy_inset.set(xticks=[],yticks=[])
        entropy_inset.text(.5,.5,'MPO pending',ha='center',va='center',
                           fontsize=7 if large_insets else 6,
                           transform=entropy_inset.transAxes,color='.4')
    if compression_entropy and not after_only:
        joint_ax.legend(handles=[
            Line2D([], [], color='.25', ls='none', marker='o', ms=3.8, mew=.65,
                   mfc='white', label='Before trace/compression'),
            Line2D([], [], color='.25', ls='none', marker='o', ms=1.8, mew=.35,
                   mfc='.25', label='After compression' if system_entropy else 'After compression/reset')],
            loc='upper center', bbox_to_anchor=(.5, -.36), frameon=False,
            ncol=2, columnspacing=1, fontsize=5.5, handlelength=1, handletextpad=.5)
    error_ax.set(xlim=(0, 10), xticks=[0, 5, 10], yticks=[1e-6, 1e-4, 1e-2])
    error_ax.set_ylabel(r'$|\Delta E|/L$', fontsize=7.5 if large_insets else 6.5, labelpad=1)
    error_ax.tick_params(labelsize=6.5 if large_insets else 5.5, length=2, pad=1)
    error_ax.tick_params(which='minor', length=1)
    error_ax.grid(alpha=.15)
    if large_insets:
        error_limits=data.get('energy_error_ylim',[1e-3,1])
        error_ticks=[10.0**k for k in range(-8,1)
                     if error_limits[0]<=10.0**k<=error_limits[1]]
        error_ax.set(ylim=error_limits, yticks=error_ticks)
        entropy_inset.remove()
    elif data.get('plot_all_mpo',False):
        largest=max(abs(r['errors']['energy_per_site']) for c in data['cases']
                    for r in c['endpoints'] + ([] if endpoints_only else c.get('partial_evolution', [])))
        error_ax.set_ylim(1e-6,max(1e-2,1.5*largest))
    main_ticks = [0, 5, 10] if max_round == 10 else list(range(0, max_round+1))
    for i, ax in enumerate((energy_ax, joint_ax)):
        ax.set(xlim=(0, max_round), xticks=main_ticks)
        ax.set_title(f'({chr(97+i)})', loc='left', fontsize=9, pad=3)
        ax.grid(alpha=.18)
    if layout is None:
        energy_ax.tick_params(labelbottom=False)
    else:
        energy_ax.set_xlabel('Cooling round')
    joint_ax.set_xlabel('Cooling round')
    # The raw ZZ contractions need no Gaussian assumption about the LPDO.
    zz_dims=tuple(data.get('zz_dimensions',[100,4]))
    zz_case = next(case for case in data['cases']
                   if (case['settings']['D'], case['settings']['K']) == zz_dims)
    cmap, norm = plt.get_cmap('viridis'), Normalize(0, 10)
    zz_backward_only = backward_only or data.get('plot_zz_backward_only', False)
    for row in zz_case['endpoints']:
        if zz_backward_only and (row['channel_index'] == 0 or row['channel_index'] % 2):
            continue
        distance = np.asarray(row['zz_distances'])
        values = np.abs(row['zz_correlations'])
        keep = (distance >= 1) & (distance <= 8)
        # The maximally mixed initial state has exactly zero ZZ: omit zeros
        # from the log plot rather than introducing an arbitrary positive floor.
        values = np.where(values > 0, values, np.nan)
        if not np.isfinite(values[keep]).any():
            continue
        forward = row['channel_index'] % 2 == 1
        color = cmap(norm((row['channel_index'] + 1) // 2))
        zz_ax.plot(distance[keep], values[keep], color=color,
                   ls='--' if forward else '-', marker='x', ms=2.2, mew=.4,
                   mfc='none', lw=.65)
    # Match the global D=100 curves' round colors in the correlation panel.
    local_zz = next((case for case in data['cases']
                     if case.get('compression_method')=='local_renyi2_disentangler'
                     and (case['settings']['D'],case['settings']['K'])==zz_dims),None)
    if local_zz:
        for row in local_zz['endpoints']:
            if row['channel_index']==0 or (zz_backward_only and row['channel_index']%2):
                continue
            distance=np.asarray(row['zz_distances']);values=np.abs(row['zz_correlations'])
            keep=(distance>=1)&(distance<=8)&(values>0)
            zz_ax.plot(distance[keep],values[keep],color=cmap(norm((row['channel_index']+1)//2)),
                       ls='-.',marker='x',ms=2.2,mew=.45,lw=.65)
    zz_handles = [Line2D([], [], color='.25', ls='--', label='forward'),
                  Line2D([], [], color='.25', ls='-', label='backward')]
    if zz_backward_only:
        zz_handles = []
    if local_zz:
        zz_handles += [Line2D([],[],color='.25',ls='-',marker='o',ms=2,label='Global polar'),
                       Line2D([],[],color='.25',ls='-.',marker='x',ms=2,label='Local disentangler')]
    if data.get('plot_ground_zz', False):
        distance = np.asarray(zz_case['endpoints'][0]['zz_distances'])
        ground_zz = np.abs(ground_zz_correlations(zz_case['settings'], distance))
        keep = (distance >= 1) & (distance <= 8) & (ground_zz > 0)
        reference, = zz_ax.plot(distance[keep], ground_zz[keep], color='k',
                               ls='-.', marker='D', ms=2.6, mew=.5, mfc='white',
                               lw=.65, zorder=3, label='Ground state (odd $r$)')
        zz_handles.append(reference)
    zz_ax.set(xscale='log', yscale='log', xlim=(.95, 8.4),
              xlabel='Distance $r$', ylabel=r'$|\langle Z_cZ_{c+r}\rangle|$')
    zz_ax.set_xticks([1, 2, 4, 8])
    zz_ax.xaxis.set_major_formatter(ScalarFormatter())
    zz_ax.xaxis.set_minor_formatter(NullFormatter())
    zz_ax.set_title('(c)', loc='left', fontsize=9, pad=4)
    zz_ax.set_title(rf'$(D,K)=({zz_dims[0]},{zz_dims[1]})$', fontsize=8, pad=4)
    zz_ax.tick_params(which='both', direction='in', top=True, right=True, width=.6)
    zz_ax.legend(handles=zz_handles,
                 loc='lower left' if local_zz else ('upper right' if data.get('initial_state') == 'neel' else 'lower right'),
                 bbox_to_anchor=None if local_zz else ((1, .95) if data.get('initial_state') == 'neel' else None),
                 frameon=False, fontsize=6, handlelength=2)
    cax = fig.add_axes(panel_rect([.845, .075, .022, .34], bottom_panel=True)) if layout is None else layout_cax
    colorbar = fig.colorbar(ScalarMappable(norm=norm, cmap=cmap), cax=cax,
                           orientation='vertical', ticks=range(0, 11, 2))
    colorbar.set_label('Cooling round', fontsize=7, labelpad=3)
    cax.tick_params(labelsize=5.5, length=2, pad=1)
    colorbar.outline.set_linewidth(.5)
    handles, labels = energy_ax.get_legend_handles_labels()
    order = [0, 1, 3, 5, 2, 4] if len(handles)==6 and not data.get('plot_all_mpo',False) else list(range(len(handles)))
    handles = [handles[i] for i in order]
    labels = [labels[i] for i in order]
    if layout is not None:
        return handles, labels
    if large_insets and after_only:
        channel_handles = [] if backward_only else [
            Line2D([], [], color='.25', ls='none', marker='o', ms=2.8,
                   mew=.5, mfc='white', label='Forward'),
            Line2D([], [], color='.25', ls='none', marker='o', ms=2.8,
                   mew=.5, mfc='.25', label='Backward')]
        fig.legend([handles[0]] + channel_handles,
                   [labels[0]] + [handle.get_label() for handle in channel_handles],
                   loc='upper center', bbox_to_anchor=(.51, 1),
                   ncol=1 if backward_only else 3,
                   frameon=False, fontsize=6.2, columnspacing=.8, handlelength=1.6,
                   handletextpad=.5)
        fig.legend(handles[1:], labels[1:], loc='upper center',
                   bbox_to_anchor=(.51, .971), ncol=2, frameon=False,
                   fontsize=6.2, columnspacing=1, handlelength=2.2)
    else:
        fig.legend(handles, labels, loc='upper center', bbox_to_anchor=(.51, 1),
                   ncol=2, frameon=False, fontsize=6.2, columnspacing=1, handlelength=2.2)
    save_figure(fig, OUTPUT/output_stem, dpi=220)
    plt.close(fig)


if __name__ == '__main__':
    import argparse
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data',type=Path)
    parser.add_argument('--output',default='fermionic_filter_eq3')
    args=parser.parse_args()
    main(args.data,args.output)
