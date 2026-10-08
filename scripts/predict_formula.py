"""Command-line formula prediction for single MS/MS spectra.

Examples:
    # From an MGF file (each spectrum in the file is predicted):
    python scripts/predict_formula.py --mgf my_spectrum.mgf --adduct "[M+H]+"

    # From an inline peak list:
    python scripts/predict_formula.py \
        --precursor-mz 180.0634 --adduct "[M+H]+" \
        --peaks "60.0213:40 73.0290:100 103.0545:12 180.0634:5"

    # Unknown adduct form (model has a native 'Unknown' bucket):
    python scripts/predict_formula.py --mgf my_spectrum.mgf

Output: JSON (list of per-spectrum prediction results) to stdout or --output.
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.inference import MStoicPredictor, read_mgf


def _parse_peaks(peaks_str: str):
    """Parse "mz:int,mz:int ..." (comma/space separated) into two lists."""
    mz, intensity = [], []
    for tok in peaks_str.replace(',', ' ').split():
        m, _, i = tok.partition(':')
        if not i:
            raise ValueError(f"Peak token {tok!r} must be 'mz:intensity'")
        mz.append(float(m))
        intensity.append(float(i))
    return mz, intensity


def main():
    ap = argparse.ArgumentParser(description='MStoic single-spectrum formula prediction')
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument('--mgf', type=str, help='MGF file with one or more spectra')
    src.add_argument('--peaks', type=str,
                     help='Inline peak list: "mz1:int1 mz2:int2 ..."')
    ap.add_argument('--precursor-mz', type=float, default=None,
                    help='Precursor m/z (required with --peaks)')
    ap.add_argument('--adduct', type=str, default=None,
                    help='Precursor adduct, e.g. "[M+H]+". Omit for unknown.')
    ap.add_argument('--collision-energy', type=float, default=None)
    ap.add_argument('--is-nce', action='store_true',
                    help='The collision energy is a normalized CE.')
    ap.add_argument('--ion-mode', type=str, default=None,
                    choices=['positive', 'negative'],
                    help='Default: inferred from the adduct sign (else positive).')
    ap.add_argument('--mode', type=str, default='corrected',
                    choices=['direct', 'corrected', 'both'])
    ap.add_argument('--topk', type=int, default=5)
    # Correction overrides (defaults reproduce the paper evaluation pipeline)
    ap.add_argument('--mass-tol-ppm', type=float, default=None)
    ap.add_argument('--max-h-adjust', type=int, default=None)
    ap.add_argument('--max-total-change', type=int, default=None)
    ap.add_argument('--tie-break', type=str, default=None, choices=['l1', 'dbe'])
    ap.add_argument('--use-predicted-adduct-for-correction', action='store_true',
                    help='If the adduct is unknown, derive the neutral mass from '
                         'the model-predicted adduct for correction.')
    ap.add_argument('--checkpoint', type=str, default=None)
    ap.add_argument('--config', type=str, default=None)
    ap.add_argument('--device', type=str, default='auto')
    ap.add_argument('--output', type=str, default=None, help='Write JSON here instead of stdout')
    args = ap.parse_args()

    if args.mgf:
        spectra = read_mgf(args.mgf)
        if not spectra:
            print('No spectra found in MGF file.', file=sys.stderr)
            sys.exit(1)
        # CLI-level condition flags apply to every spectrum in the file
        # (per-spectrum values already present in the MGF take precedence).
        for s in spectra:
            s.setdefault('adduct', args.adduct)
            if args.adduct is not None:
                s['adduct'] = args.adduct
            if args.collision_energy is not None:
                s['collision_energy'] = args.collision_energy
                s['is_nce'] = args.is_nce
            if args.ion_mode is not None:
                s['ion_mode'] = args.ion_mode
    else:
        if args.precursor_mz is None:
            print('--precursor-mz is required with --peaks', file=sys.stderr)
            sys.exit(1)
        mz, intensity = _parse_peaks(args.peaks)
        spectra = [dict(mz=mz, intensity=intensity, precursor_mz=args.precursor_mz,
                        adduct=args.adduct, collision_energy=args.collision_energy,
                        is_nce=args.is_nce, ion_mode=args.ion_mode)]

    for s in spectra:
        if args.use_predicted_adduct_for_correction:
            s['use_predicted_adduct_for_correction'] = True

    overrides = {}
    for k in ('mass_tol_ppm', 'max_h_adjust', 'max_total_change', 'tie_break'):
        v = getattr(args, k)
        if v is not None:
            overrides[k] = v

    # keep stdout clean for JSON output (model loader prints go to stderr)
    import contextlib
    with contextlib.redirect_stdout(sys.stderr):
        predictor = MStoicPredictor(checkpoint=args.checkpoint, config=args.config,
                                    device=args.device)
        results = predictor.predict_batch(spectra, mode=args.mode, topk=args.topk,
                                          **overrides)
    payload = [r.to_dict() for r in results]
    text = json.dumps(payload, indent=2, ensure_ascii=False)
    if args.output:
        Path(args.output).parent.mkdir(parents=True, exist_ok=True)
        Path(args.output).write_text(text, encoding='utf-8')
        print(f'Wrote {len(payload)} result(s) to {args.output}', file=sys.stderr)
    else:
        print(text)


if __name__ == '__main__':
    main()
