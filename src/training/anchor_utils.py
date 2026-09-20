"""Anchor spectrum preparation utilities."""

import torch


def prepare_anchor_batch(anchors, adduct_list, max_peaks, device):
    """Convert raw anchor spectra into batched tensors for encoding.

    Args:
        anchors: List of anchor dicts from dataset.get_anchor_spectra()
        adduct_list: List of adduct strings from config
        max_peaks: Maximum number of peaks
        device: torch device

    Returns:
        Dict of tensors ready for model.encode_anchors()
    """
    K = len(anchors)
    adduct_to_index = {a: i for i, a in enumerate(adduct_list)}
    default_adduct_index = 0

    mz = torch.zeros(K, max_peaks, device=device)
    intensity = torch.zeros(K, max_peaks, device=device)
    collision_energy = torch.zeros(K, device=device)
    is_nce = torch.zeros(K, device=device)
    ion_mode = torch.zeros(K, dtype=torch.long, device=device)
    adduct_index = torch.zeros(K, dtype=torch.long, device=device)
    precursor_mask = torch.zeros(K, max_peaks, device=device)

    for i, anchor in enumerate(anchors):
        peaks = list(anchor['peaks'])
        precursor_mz = anchor.get('precursor_mz', 0.0)

        # Find precursor in peak list: select STRONGEST within tolerance
        precursor_idx = None
        precursor_intensity = -1.0
        if precursor_mz > 0:
            for j, (mz_val, intensity_val) in enumerate(peaks):
                if abs(mz_val - precursor_mz) < 0.02:
                    if intensity_val > precursor_intensity:
                        precursor_intensity = intensity_val
                        precursor_idx = j

        # If precursor not found, add virtual precursor with intensity=0
        if precursor_idx is None and precursor_mz > 0:
            peaks.append((precursor_mz, 0.0))
            precursor_idx = len(peaks) - 1

        # Truncate by intensity: keep top (max_peaks-1) non-precursor peaks + precursor
        if len(peaks) > max_peaks:
            if precursor_idx is not None:
                other_peaks = [(j, p) for j, p in enumerate(peaks) if j != precursor_idx]
                other_peaks_sorted = sorted(other_peaks, key=lambda x: x[1][1], reverse=True)
                selected_other = other_peaks_sorted[:max_peaks - 1]
                selected_indices = {j for j, _ in selected_other}
                selected_indices.add(precursor_idx)
            else:
                peaks_sorted = sorted(enumerate(peaks), key=lambda x: x[1][1], reverse=True)
                selected_indices = {j for j, _ in peaks_sorted[:max_peaks]}

            # Preserve original order for consistency
            peaks = [peaks[j] for j in range(len(peaks)) if j in selected_indices]

            # Update precursor_idx in filtered list
            if precursor_idx is not None:
                for j, (mz_val, _) in enumerate(peaks):
                    if abs(mz_val - precursor_mz) < 0.02:
                        precursor_idx = j
                        break

        # Sort by m/z ascending (mirrors SpectrumDataset logic)
        peaks = sorted(peaks, key=lambda p: p[0])

        N = len(peaks)  # Guaranteed <= max_peaks
        for j in range(N):
            mz[i, j] = peaks[j][0]
            intensity[i, j] = peaks[j][1]

        collision_energy[i] = anchor.get('collision_energy', 0.0)
        is_nce[i] = anchor.get('is_nce', 0)
        ion_mode[i] = anchor.get('ion_mode', 0)
        adduct_str = anchor.get('adduct', '')
        adduct_index[i] = adduct_to_index.get(adduct_str, default_adduct_index)

        # Precursor mask: select STRONGEST peak within tolerance
        if precursor_mz > 0:
            best_idx = None
            best_intensity = -1.0
            for j in range(N):
                if abs(peaks[j][0] - precursor_mz) < 0.02:
                    if peaks[j][1] > best_intensity:
                        best_intensity = peaks[j][1]
                        best_idx = j
            if best_idx is not None:
                precursor_mask[i, best_idx] = 1.0

    return {
        'mz': mz,
        'intensity': intensity,
        'collision_energy': collision_energy,
        'is_nce': is_nce,
        'ion_mode': ion_mode,
        'adduct': adduct_index,
        'precursor_mask': precursor_mask,
    }
