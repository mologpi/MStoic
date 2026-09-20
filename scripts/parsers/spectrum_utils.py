"""
Spectrum normalization utilities shared across parsers.

Normalization pipeline:
1. Merge m/z with intensity into pairs, delete zero-intensity peaks
2. Sort by m/z
3. Merge peaks: for consecutive peaks within 0.01 m/z, keep only the most intense
4. Base peak normalization: divide all intensities by max intensity (max -> 1.0)
5. Filter intensity < 0.001
6. If peaks > max_peaks, keep top max_peaks by intensity
"""

from typing import List


def normalize_and_filter_peaks(
    mz_list: List[float],
    intensity_list: List[float],
    max_peaks: int = 4096,
) -> List[List[float]]:
    """
    Normalize and filter spectrum peaks.

    Args:
        mz_list: List of m/z values
        intensity_list: List of intensity values (same length)
        max_peaks: Maximum number of peaks to retain (default 4096)

    Returns:
        List[List[float]]: [[m/z, intensity], ...]
    """
    if not mz_list or not intensity_list:
        return []

    # Step 0: Create pairs, filter zero/negative intensity
    peaks = [[mz, intensity] for mz, intensity in zip(mz_list, intensity_list) if intensity > 0]
    if not peaks:
        return []

    # Step 1: Sort by m/z
    peaks.sort(key=lambda p: p[0])

    # Step 2: Merge peaks — for consecutive peaks within 0.01 m/z, keep the most intense
    merged = []
    current_group_mz = [peaks[0][0]]
    current_group_intensity = [peaks[0][1]]

    for mz, intensity in peaks[1:]:
        if mz - current_group_mz[-1] <= 0.01:
            current_group_mz.append(mz)
            current_group_intensity.append(intensity)
        else:
            best_idx = max(range(len(current_group_intensity)), key=lambda i: current_group_intensity[i])
            merged.append([current_group_mz[best_idx], current_group_intensity[best_idx]])
            current_group_mz = [mz]
            current_group_intensity = [intensity]

    # Don't forget the last group
    best_idx = max(range(len(current_group_intensity)), key=lambda i: current_group_intensity[i])
    merged.append([current_group_mz[best_idx], current_group_intensity[best_idx]])

    if not merged:
        return []

    # Step 4: Base peak normalization
    max_intensity = max(p[1] for p in merged)
    if max_intensity > 0:
        for p in merged:
            p[1] /= max_intensity

    # Step 5: Filter intensity < 0.001
    merged = [p for p in merged if p[1] >= 0.001]

    if not merged:
        return []

    # Step 6: If peaks > max_peaks, keep top max_peaks by intensity
    if len(merged) > max_peaks:
        merged.sort(key=lambda p: p[1], reverse=True)
        merged = merged[:max_peaks]
        merged.sort(key=lambda p: p[0])

    return merged
