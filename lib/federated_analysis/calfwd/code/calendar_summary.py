import json
from pathlib import Path
import sys

root = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(root / 'scripts'))
import fleetpaths


def main():
    runs = Path(__file__).resolve().parents[1] / 'out'
    primary = runs / 'pilot_d017d/A90fwd'
    results = json.loads((primary / 'results.json').read_text())
    if results['n_files'] != results['B_expected']:
        raise ValueError('The primary calendar-forward refit is incomplete')
    diagnostics = {}
    for i in range(results['B_expected']):
        draw = json.loads((primary / 'draws' / f'draw{i:03d}.json').read_text())
        if draw['i'] != i or draw['key'] != results['key']:
            raise ValueError(f'Calendar-forward draw {i} does not match the assembled analysis')
        for centre in ('ams5', 'iad1', 'phx1', 'sac0', 'sac2'):
            counts = diagnostics.setdefault(centre, {'inadmissible_grid_points': 0, 'draws_with_unavailable_fits': 0})
            counts['inadmissible_grid_points'] += draw['inadmissible'].get(f'one_{centre}', 0)
            counts['draws_with_unavailable_fits'] += f'one_{centre}|tuned' in draw['use2']['unavailable']
    comparisons = [
        json.loads((runs / 'desc' / cell / 'fixed_capture.json').read_text())
        for cell in ('A120fwd', 'E90fwd')
    ]
    dest = fleetpaths.out_dir('tables') / 'calendar_sensitivity.json'
    dest.write_text(json.dumps({'fixed_prediction': comparisons, 'primary_refit_by_center': diagnostics}, indent=2) + '\n')
    print(dest)


if __name__ == '__main__':
    main()
