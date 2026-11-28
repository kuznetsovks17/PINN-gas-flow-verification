#!/usr/bin/env python3
"""Regenerate five JIIP table fragments from unchanged, full-precision CSV data.

This is formatting only. It never trains a model, runs a forward solver,
changes a metric, or aggregates across cases or regions.
"""
from pathlib import Path
from decimal import Decimal, ROUND_HALF_EVEN
import argparse
import csv
import hashlib
import json

ROOT = Path(__file__).resolve().parent
REPOSITORY = ROOT.parent
D = Decimal
RECORDED = []


def read(name):
    path = ROOT / 'data' / name
    return list(csv.DictReader(path.open(newline='')))


def value(raw):
    x = D(str(raw))
    if not x.is_finite() or x < 0:
        raise ValueError(f'Invalid numerical value: {raw}')
    return x


def significant(raw, digits=3):
    x = value(raw)
    if x == 0:
        return '0'
    quantum = D(1).scaleb(x.adjusted() - digits + 1)
    rounded = x.quantize(quantum, rounding=ROUND_HALF_EVEN)
    if rounded.adjusted() != x.adjusted():
        quantum = D(1).scaleb(rounded.adjusted() - digits + 1)
        rounded = x.quantize(quantum, rounding=ROUND_HALF_EVEN)
    return format(rounded, 'f')


def pair(mean, sd, scale='1'):
    mean, sd = value(mean) / D(scale), value(sd) / D(scale)
    if sd <= 0:
        raise ValueError('These published ensemble rows require positive sample SD.')
    quantum = D(1).scaleb(sd.adjusted() - 1)
    rounded = sd.quantize(quantum, rounding=ROUND_HALF_EVEN)
    if rounded.adjusted() != sd.adjusted():
        quantum = D(1).scaleb(rounded.adjusted() - 1)
        rounded = sd.quantize(quantum, rounding=ROUND_HALF_EVEN)
    return format(mean.quantize(quantum, rounding=ROUND_HALF_EVEN), 'f'), format(rounded, 'f')


def column_format(strings):
    pieces = [s.split('.') for s in strings]
    integer = max(len(p[0]) for p in pieces)
    fractional = max(len(p[1]) if len(p) > 1 else 0 for p in pieces)
    return f'D{{.}}{{.}}{{{integer}.{fractional}}}'


def table(filename, label, caption, spec, headings, rows, separators=()):
    lines = [
        '% Generated from full-precision, hash-checked source CSV files.',
        r'\begin{table}[!htbp]', r'\centering',
        r'\caption{' + caption + '}', r'\label{' + label + '}',
        r'\begin{tabular*}{\linewidth}{' + spec + '}',
        ' & '.join(headings) + r' \\', r'\midrule', r'\starttabularbody',
    ]
    for i, row in enumerate(rows):
        if i in separators:
            lines.append(r'\addlinespace')
        lines.append(' & '.join(row) + r' \\')
    lines += [r'\end{tabular*}', r'\end{table}', '']
    return filename, '\n'.join(lines)


def orders():
    source = read('known_control_a_self_convergence.csv')
    indexed = {(r['family'], r['region'], r['field']): r for r in source}
    rows = []
    for region, title in [('global', 'Global'), ('left_core', 'Left core'), ('right_core', 'Right core')]:
        for i, field in enumerate(('rho', 'u', 'T')):
            vals = [indexed[family, region, field][key]
                    for family in ('spatial', 'temporal')
                    for key in ('observed_order_012', 'observed_order_123')]
            shown = [format(D(x).quantize(D('.01'), rounding=ROUND_HALF_EVEN), 'f') for x in vals]
            rows.append([title if i == 0 else '', {'rho': r'$\rho$', 'u': '$u$', 'T': '$T$'}[field]] + shown)
            RECORDED.append({'table': 1, 'region': region, 'quantity': field, 'raw': vals, 'display': shown})
    filename, content = table('forward_convergence_table.tex', 'tab:forward-convergence',
        r'Observed FEM self-convergence orders at the prescribed case-A generating controls, computed by '
        r'\eqref{eq:fem-observed-order}. Spatial triplets are $(336,672,1344)$ and $(672,1344,2688)$ '
        r'elements, respectively, at 800 time steps. Temporal triplets are $(200,400,800)$ and '
        r'$(400,800,1600)$ steps, respectively, on the 1,344-element mesh. The inlet and outlet cores '
        r'are defined in \eqref{eq:cores}. Differences between the saved 41-time bilinear reconstructions '
        r'are integrated exactly, using each region\textquotesingle s own measure.',
        r'l!{\extracolsep{\fill}}l' + 'D{.}{.}{1.2}' * 4,
        ['Region', 'Field', r'\multicolumn{2}{c}{Spatial refinement}',
         r'\multicolumn{2}{c}{Temporal refinement}'], rows, (3, 6))
    subheadings = [r'\multicolumn{1}{c}{' + heading + '}'
                   for heading in ('Coarser triplet', 'Finer triplet') * 2]
    second_header = (r'\cmidrule(lr){3-4}\cmidrule(lr){5-6}' + '\n'
                     + ' & & ' + ' & '.join(subheadings) + r' \\' + '\n'
                     + r'\midrule')
    return filename, content.replace(r'\midrule', second_header, 1)


def state():
    index = {(r['case'], r['variable'], r['region'], r['metric']): r
             for r in read('full_state_group_statistics.csv')}
    rows = []
    names = {'density': r'$\rho$ ($10^{-3}\,\mathrm{kg\,m^{-3}}$)',
             'velocity': r'$u$ ($\mathrm{m\,s^{-1}}$)', 'temperature': '$T$ (K)'}
    for case in ('A', 'B'):
        for i, field in enumerate(('density', 'velocity', 'temperature')):
            rms = index[case, field, 'all', 'rms_error']
            relative = index[case, field, 'all', 'relative_fem_percent']
            maximum = index[case, field, 'all', 'sampled_max_abs_error']
            if any(int(r['n']) != 10 for r in (rms, relative, maximum)):
                raise ValueError('All ten principal runs are required.')
            scale = '.001' if field == 'density' else '1'
            physical = pair(rms['mean'], rms['sample_sd'], scale)
            relative_display = pair(relative['mean'], relative['sample_sd'], '.01')
            largest = significant(D(maximum['maximum']) / D(scale))
            shown = list(physical + relative_display) + [largest]
            rows.append([case if i == 0 else '', names[field]] + shown)
            RECORDED.append({'table': 2, 'case': case, 'quantity': field,
                'raw': [rms['mean'], rms['sample_sd'], relative['mean'], relative['sample_sd'], maximum['maximum']],
                'physical_scale': scale, 'relative_percent_scale': '.01', 'display': shown})
    numeric = [column_format([r[i] for r in rows]) for i in range(2, 7)]
    spec = r'l!{\extracolsep{\fill}}l' + numeric[0] + r'@{\extracolsep{0pt}\,${}\pm{}$\,}' + numeric[1] + r'!{\extracolsep{\fill}}' + numeric[2] + r'@{\extracolsep{0pt}\,${}\pm{}$\,}' + numeric[3] + r'!{\extracolsep{\fill}}' + numeric[4]
    return table('full_state_table.tex', 'tab:full-state',
        r'Complete-state PINN--FEM discrepancies at the recovered controls. RMS entries are mean $\pm$ sample '
        r'standard deviation over ten runs. Dimensional errors and the largest sampled difference use the units '
        r'shown beside each quantity. Relative RMS is normalized by each run\textquotesingle s FEM norm and '
        r'reported in $10^{-2}\%$: an entry of 3.02 denotes $0.0302\%$. The last column is the largest absolute '
        r'discrepancy on the common verification nodes over all ten runs.',
        spec, ['Case', 'Quantity and unit', r'\multicolumn{2}{c}{Dimensional RMS}',
        r'\multicolumn{2}{c}{\shortstack{Relative RMS\\($10^{-2}\%$)}}',
        r'\multicolumn{1}{c}{\shortstack{Largest sampled\\difference}}'], rows, (3,))


def derived():
    source = [r for r in read('derived_state_metrics_summary.csv') if r['region'] == 'global']
    index = {(r['case'], r['quantity']): r for r in source}
    names = {'pressure': '$P$ (Pa)', 'mass_flux': r'$J_m$ ($\mathrm{kg\,m^{-2}\,s^{-1}}$)',
             'total_energy_density': r'$E_{\mathrm{tot}}$ ($\mathrm{J\,m^{-3}}$)'}
    rows = []
    for case in ('A', 'B'):
        for i, field in enumerate(('pressure', 'mass_flux', 'total_energy_density')):
            r = index[case, field]
            if int(r['n_runs']) != 10: raise ValueError('All ten principal runs are required.')
            shown = list(pair(r['mean_rms'], r['sample_sd_rms']) +
                         pair(r['mean_relative_rms_percent'], r['sample_sd_relative_rms_percent'], '.01'))
            rows.append([case if i == 0 else '', names[field]] + shown)
            RECORDED.append({'table': 3, 'case': case, 'quantity': field,
                'raw': [r['mean_rms'], r['sample_sd_rms'], r['mean_relative_rms_percent'], r['sample_sd_relative_rms_percent']],
                'physical_scale': '1', 'relative_percent_scale': '.01', 'display': shown})
    numeric = [column_format([r[i] for r in rows]) for i in range(2, 6)]
    spec = r'l!{\extracolsep{\fill}}l' + numeric[0] + r'@{\extracolsep{0pt}\,${}\pm{}$\,}' + numeric[1] + r'!{\extracolsep{\fill}}' + numeric[2] + r'@{\extracolsep{0pt}\,${}\pm{}$\,}' + numeric[3]
    return table('derived_state_table.tex', 'tab:derived-state',
        r'Global PINN--FEM discrepancies in derived physical quantities, reported as mean $\pm$ sample standard '
        r'deviation over ten runs. Relative RMS is normalized by each run\textquotesingle s corresponding FEM quantity '
        r'before averaging. Relative entries are in $10^{-2}\%$: 3.8 denotes $0.038\%$. Pressure, mass flux, and '
        r'total energy density are defined in \eqref{eq:derived-quantities}.',
        spec, ['Case', 'Quantity and unit', r'\multicolumn{2}{c}{Dimensional RMS}',
        r'\multicolumn{2}{c}{\shortstack{Relative RMS\\($10^{-2}\%$)}}'], rows, (3,))


def resolution():
    source = [r for r in read('full_state_refinements.csv') if r['region'] == 'all']
    index = {(r['case'], r['variable'], r['refinement']): r['baseline_to_refined_rms'] for r in source}
    for case in ('A', 'B'):
        for r in read(f'targeted_check_metrics_{case}.csv'):
            if r['region'] == 'all' and r['check'] == 'output_41_to_401':
                index[case, r['field'], 'saved_time'] = r['RMS']
    names = {'density': r'$\rho$', 'velocity': '$u$', 'temperature': '$T$'}
    units = {'density': r'$10^{-5}\,\mathrm{kg\,m^{-3}}$',
             'velocity': r'$10^{-3}\,\mathrm{m\,s^{-1}}$', 'temperature': r'$10^{-3}\,\mathrm K$'}
    rows = []
    for case in ('A', 'B'):
        for i, field in enumerate(('density', 'velocity', 'temperature')):
            scale = '.00001' if field == 'density' else '.001'
            raw = [index[case, field, kind] for kind in ('spatial', 'temporal', 'combined', 'saved_time')]
            shown = [significant(D(x) / D(scale)) for x in raw]
            rows.append([case if i == 0 else '', names[field], units[field]] + shown)
            RECORDED.append({'table': 4, 'case': case, 'quantity': field, 'raw': raw, 'physical_scale': scale, 'display': shown})
    spec = r'l!{\extracolsep{\fill}}ll' + ''.join(column_format([r[i] for r in rows]) for i in range(3, 7))
    return table('numerical_checks_table.tex', 'tab:state-resolution',
        r'RMS changes in the FEM state for seed 150001 of each case, in the row\textquotesingle s stated units. '
        r'The first three columns compare spatial, temporal, and combined refinements with the 672-element, '
        r'400-step baseline; all retain 41 snapshots. Their headings give elements/steps. The last column '
        r'increases the saved snapshots from 41 to every baseline time level (401). Recovered controls remain fixed.',
        spec, ['Case', 'Field', 'Unit'] + [r'\multicolumn{1}{c}{\shortstack{' + s + '}}' for s in
        (r'Spatial\\1,344/400', r'Temporal\\672/800', r'Combined\\1,344/800', r'Saved time\\41 to 401')], rows, (3,))


def variants(source=None):
    if source is None:
        source = read('complete_state_summary.csv')
    index = {(r['case'], r['region'], r['quantity']): r for r in source}
    cases = [('thermal_ic', 'Thermal IC'), ('pressure_ic', 'Pressure IC'),
             ('fast_startup', 'Fast startup'), ('independent_thermal_bc', 'Thermal BC')]
    regions = [('global', '$Q$'), ('left_core', '$C_L$'), ('right_core', '$C_R$')]
    if len(index) != 36: raise ValueError('Exactly36distinct case/region/quantity rows are required.')
    rows = []
    for case, title in cases:
        for i, (region, label) in enumerate(regions):
            numbers = []
            for field in ('density', 'velocity', 'temperature'):
                r = index[case, region, field]
                if int(r['n_runs']) != 5: raise ValueError('All five prescribed runs are required.')
                shown = pair(r['mean_relative_percent'], r['sample_sd_relative_percent'], '.01')
                numbers += list(shown)
                RECORDED.append({'table': 5, 'case': case, 'region': region, 'quantity': field,
                    'raw': [r['mean_relative_percent'], r['sample_sd_relative_percent']],
                    'relative_percent_scale': '.01', 'display': list(shown)})
            rows.append([title if i == 0 else '', label] + numbers)
    numeric = [column_format([r[i] for r in rows]) for i in range(2, 8)]
    spec = r'l!{\extracolsep{\fill}}l' + ''.join(numeric[i] + r'@{\extracolsep{0pt}\,${}\pm{}$\,}' + numeric[i+1] + (r'!{\extracolsep{\fill}}' if i < 4 else '') for i in (0, 2, 4))
    return table('physical_data_extension_table.tex', 'tab:physical-data-extension',
        r'Complete-state verification across the four prescribed-data variants. Entries are mean $\pm$ sample '
        r'standard deviation over all five runs, in $10^{-2}\%$: 3.65 denotes $0.0365\%$. Each relative RMS is '
        r'normalized by that run\textquotesingle s FEM component norm. The domain $Q$ and cores $C_L,C_R$ use '
        r'the physical measures in \eqref{eq:state-metrics} and \eqref{eq:cores}; case definitions are given in '
        r'Section~\ref{sec:physical-data-extension}.',
        spec, ['Case', 'Region'] + [r'\multicolumn{2}{c}{\shortstack{' + s + r'\\($10^{-2}\%$)}}' for s in
        ('Density', 'Velocity', 'Temperature')], rows, (3, 6, 9))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=REPOSITORY / 'build' / 'tables',
                        help='Directory for table fragments and audit JSON files.')
    args = parser.parse_args()
    manifest = json.loads((ROOT / 'input_manifest.json').read_text())
    for name, record in manifest.items():
        if hashlib.sha256((ROOT / 'data' / name).read_bytes()).hexdigest() != record['sha256']:
            raise ValueError(f'Source-data hash changed: {name}')
    args.output.mkdir(parents=True, exist_ok=True)
    generated = {}
    for make in (orders, state, derived, resolution, variants):
        name, content = make()
        path = args.output / name
        path.write_text(content)
        generated[name] = hashlib.sha256(path.read_bytes()).hexdigest()
    (args.output / 'displayed_values.json').write_text(json.dumps(RECORDED, indent=2) + '\n')
    validation = []
    for record in RECORDED:
        number = record['table']
        physical = record.get('physical_scale', '1')
        relative = record.get('relative_percent_scale', '1')
        factors = ([physical, physical, relative, relative, physical] if number == 2
                   else [physical, physical, relative, relative] if number == 3
                   else [physical] * 4 if number == 4
                   else [relative] * 2 if number == 5 else ['1'] * 4)
        for entry, (raw, shown, factor) in enumerate(zip(record['raw'], record['display'], factors)):
            original, displayed, scale = D(raw), D(shown), D(factor)
            half_unit = D(1).scaleb(displayed.as_tuple().exponent) * scale / 2
            error = abs(original - displayed * scale)
            if error > half_unit or (original > 0 and displayed == 0):
                raise ValueError(f'Rounding verification failed: {record}, entry {entry}')
            validation.append({'table': number, 'case': record.get('case'),
                'region': record.get('region'), 'quantity': record.get('quantity'),
                'entry': entry, 'raw': raw, 'display': shown, 'scale': factor,
                'rounding_error_original_units': str(error),
                'half_display_unit_original_units': str(half_unit), 'passed': True})
    (args.output / 'rounding_validation.json').write_text(json.dumps({
        'numeric_cells': len(validation), 'all_within_half_display_unit': True,
        'positive_entries_rounded_to_zero': 0, 'source_data_hashes_unchanged': True,
        'checks': validation}, indent=2) + '\n')
    (args.output / 'formatting_manifest.json').write_text(json.dumps({
        'operation': 'Presentation only; source datasets unchanged.',
        'rounding': 'Decimal, nearest, half-even at exact decimal ties; one rounding from original CSV values.',
        'precision': {'orders': '2decimalplaces', 'deterministic_errors_and_maxima': '3significantdigits',
                      'sample_sd': '2significantdigits', 'mean': 'Same decimal place as rounded SD'},
        'relative_percent_display_scale': '0.01',
        'preamble_dependency': 'dcolumn (booktabs and journal table rules provided by dgruyter)',
        'generated_fragment_sha256': generated,
        'entries_recorded': len(RECORDED),
    }, indent=2) + '\n')
    print(json.dumps({'generated': list(generated), 'data_files_verified': len(manifest),
                      'statistical_aggregations_performed': 0}, indent=2))


if __name__ == '__main__':
    main()
