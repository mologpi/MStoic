"""Minimal MGF (Mascot Generic Format) reader for the inference interface.

Pure standard library; intentionally small. Extracts per spectrum:
- ``precursor_mz`` from PEPMASS (first token)
- ``charge`` from CHARGE (e.g. ``1+``, ``2-``) → ``ion_mode``
- ``adduct`` / ``collision_energy`` / ``is_nce`` from header keys when present
  (``ADDUCT=``, ``COLLISIONENERGY=``/``COLLISION_ENERGY=``/``CE=``,
  ``NCE=``)
- peak list from ``mz intensity`` lines
"""

from typing import List, Optional, Union
from pathlib import Path

_CE_KEYS = ('COLLISIONENERGY', 'COLLISION_ENERGY', 'CE')


def _parse_charge(charge_str: str) -> Optional[str]:
    """Map MGF CHARGE value to ion_mode string ('positive'/'negative')."""
    s = charge_str.strip()
    if s.endswith('+'):
        return 'positive'
    if s.endswith('-'):
        return 'negative'
    return None


def read_mgf(path: Union[str, Path]) -> List[dict]:
    """Read an MGF file into a list of spectrum dicts for MStoicPredictor.

    Returns:
        List of dicts with keys ``mz``, ``intensity``, ``precursor_mz`` and,
        when present in the file, ``ion_mode``, ``adduct``,
        ``collision_energy``, ``is_nce``, ``title``.
    """
    spectra = []
    params = None
    peaks = None

    def _flush():
        if params is None:
            return
        mz = [p[0] for p in peaks]
        intensity = [p[1] for p in peaks]
        pepmass = params.get('PEPMASS')
        precursor_mz = float(pepmass.split()[0]) if pepmass else 0.0
        entry = {
            'mz': mz,
            'intensity': intensity,
            'precursor_mz': precursor_mz,
        }
        if 'TITLE' in params:
            entry['title'] = params['TITLE']
        charge = params.get('CHARGE')
        if charge:
            ion_mode = _parse_charge(charge)
            if ion_mode:
                entry['ion_mode'] = ion_mode
        if 'ADDUCT' in params:
            entry['adduct'] = params['ADDUCT']
        for key in _CE_KEYS:
            if key in params:
                try:
                    entry['collision_energy'] = float(params[key].split()[0])
                except (ValueError, IndexError):
                    pass
                break
        if 'NCE' in params:
            try:
                entry['collision_energy'] = float(params['NCE'].split()[0])
                entry['is_nce'] = True
            except (ValueError, IndexError):
                pass
        spectra.append(entry)

    with open(path, 'r', encoding='utf-8', errors='replace') as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            upper = line.upper()
            if upper == 'BEGIN IONS':
                params = {}
                peaks = []
            elif upper == 'END IONS':
                _flush()
                params = None
                peaks = None
            elif params is not None and '=' in line:
                key, _, value = line.partition('=')
                params[key.strip().upper()] = value.strip()
            elif peaks is not None:
                parts = line.split()
                if len(parts) >= 2:
                    try:
                        peaks.append((float(parts[0]), float(parts[1])))
                    except ValueError:
                        continue
    return spectra
