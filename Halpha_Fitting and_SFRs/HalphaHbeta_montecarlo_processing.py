import csv
import re
from collections import defaultdict
from pathlib import Path
import numpy as np
from HalphaHbeta_montecarlo_class import HalphaLineFittingandSFRS
from time import time

time_0 = time()

"""Windows filepaths"""
# Create directories
#input_dir = Path(r"C:\Users\drcla\OneDrive\MPhys Project\SII Fitting\spec1d_fluxcal_doublets")

"""Linux filepaths"""
halpha_fitting_dir = Path(__file__).resolve().parent
#__file__ is a special Python variable containing the path of the currently running Python script. 
#Parent means the directory above
input_dir = halpha_fitting_dir / "spec1d_fluxcal"
plot_dir =  halpha_fitting_dir / "Plots"
csv_dir = halpha_fitting_dir
plot_dir.mkdir(exist_ok=True)

#Reference grating that all other gratings are scaled to
REFERENCE_GRATING = "g235m"
FILENAME_PATTERN = re.compile(r"spec1d_(\d+)_(g\d+m)_")


def group_files_by_target(file_paths):
    """Group spectrum files by target ID, so every grating for a target is handled together.
    Returns {target_id: [Path, Path, ...]}"""
    groups = defaultdict(list)
    for path in file_paths:
        match = FILENAME_PATTERN.search(path.name)
        if match is None:
            print(f"Skipping {path.name}: can't extract target ID and disperser")
            continue
        groups[int(match.group(1))].append(path)
    return groups


def prepare_target(target_files):
    """Take every file for ONE target, work out which gratings contain Halpha and Hbeta,
    and if the two lines live in different files, scale the non-g235m file to match g235m.

    Returns None if the target can't be used, otherwise a dict with:
        target_id, ha_file, hb_file, ha_fitter, hb_fitter,
        fitters (every line-bearing file's fitter, keyed by path),
        scale_factor, scale_factor_err (1.0 and 0.08 if no correction was needed),
        corrected_file (the path that was scaled, or None)
    """

    #One fitter per file - this reads the redshift, flux, and which lines are covered
    fitters = {}
    for path in target_files:
        fitter = HalphaLineFittingandSFRS(str(path))
        if fitter.has_halpha or fitter.has_hbeta:
            fitters[Path(path)] = fitter

    #Which files cover each line
    halpha_candidates = [p for p, f in fitters.items() if f.has_halpha]
    hbeta_candidates = [p for p, f in fitters.items() if f.has_hbeta]

    target_id = next(iter(fitters.values())).target_id if fitters else None

    if not halpha_candidates or not hbeta_candidates:
        print(f"Target {target_id}: Halpha and/or Hbeta not covered by any grating, skipping")
        return None

    def pick_source(candidates):
        """Prefer the reference grating if it covers the line, otherwise take the first file"""
        for path in candidates:
            if fitters[path].disperser == REFERENCE_GRATING:
                return path
        return candidates[0]

    ha_file = pick_source(halpha_candidates)
    hb_file = pick_source(hbeta_candidates)

    result = {
        "target_id": target_id,
        "ha_file": ha_file,
        "hb_file": hb_file,
        "ha_fitter": fitters[ha_file],
        "hb_fitter": fitters[hb_file],
        "fitters": fitters,
        "scale_factor": 1.0,
        "scale_factor_err": 0.08,
        "corrected_file": None,
    }

    #Both lines in the same file (same grating) - nothing to equalise
    if ha_file == hb_file:
        print(f"Target {target_id}: both lines in {fitters[ha_file].disperser}, no grating correction needed")
        return result

    #Lines are in different files. One of them should be g235m, scale the other to it
    ha_is_ref = fitters[ha_file].disperser == REFERENCE_GRATING
    hb_is_ref = fitters[hb_file].disperser == REFERENCE_GRATING

    if ha_is_ref == hb_is_ref:
        #Neither (or, impossibly, both) is the reference: can't correct as intended
        print(f"Target {target_id}: lines split across {fitters[ha_file].disperser} and "
              f"{fitters[hb_file].disperser}, neither is {REFERENCE_GRATING}. Skipping")
        return None

    reference_file, other_file = (ha_file, hb_file) if ha_is_ref else (hb_file, ha_file)
    other_fitter = fitters[other_file]

    #grating_correction(path_1, path_2): path_1 is scaled to match path_2
    _, scale_factor_err, scale_factor = other_fitter.grating_correction(other_file, reference_file)

    if not np.isfinite(scale_factor) or scale_factor <= 0:
        print(f"Target {target_id}: grating correction failed (no usable overlap between "
              f"{other_fitter.disperser} and {REFERENCE_GRATING}), skipping")
        return None

    #Apply to the whole spectrum of the other grating, not just the overlap region
    other_fitter.flux = scale_factor * other_fitter.flux
    other_fitter.flux_err = scale_factor * other_fitter.flux_err
    #Keep the scale factor uncertainty on the fitter for later propagation
    other_fitter.grating_scale_factor = scale_factor
    other_fitter.grating_scale_factor_err = scale_factor_err

    print(f"Target {target_id}: scaled {other_fitter.disperser} to {REFERENCE_GRATING} "
          f"by {scale_factor:.3f} +/- {scale_factor_err:.3f}")

    result["scale_factor"] = scale_factor
    result["scale_factor_err"] = scale_factor_err
    result["corrected_file"] = other_file
    return result


#Empty lists
flux_rows = []

#Headers for csv
flux_header = [
    "target_id",
    "disperser",
    "fluxha",
    "fluxha_err",
    "redshift",
    "redshift_err",
    "sfr",
    "sfr_err_upper",
    "sfr_err_lower",
    
]
files = sorted(input_dir.glob("spec1d_*.txt"))
target_groups = group_files_by_target(files)

for index, (target_id, target_files) in enumerate(sorted(target_groups.items())):
    print(f"Target no. {index + 1} out of {len(target_groups)} (ID {target_id})")
    try:
        target = prepare_target(target_files)
        if target is None:
            continue

        for file_path, line_fitter in target["fitters"].items():
            if not line_fitter.valid:
                continue

            plot_path = plot_dir / f"{file_path.stem}.png"
            line_fitter.plot_fit(str(plot_path))

            #Quick diagnostics for each line this instance owns
            #(after grating correction, so the fluxes here are on the g235m scale)
            for line in ("Ha", "Hb"):
                fit_results = line_fitter.model_fit(line)
                if fit_results is None:
                    continue
                fitted_model = fit_results[0]
                chisq = line_fitter.chi_squared_test(fitted_model, line)
                print(f"  {line} ({line_fitter.disperser}): reduced chi2 = {chisq:.2f} ")

        #Monte Carlo: Halpha from one fitter, Hbeta from the other (same object if one file)
        ha_fitter, hb_fitter = target["ha_fitter"], target["hb_fitter"]
        mc_results = ha_fitter.monte_carlo(hb_fitter, no_realisations=500)
        if mc_results is not None:
            if ha_fitter is hb_fitter:
                disperser_label = ha_fitter.disperser
            else:
                disperser_label = f"{ha_fitter.disperser}+{hb_fitter.disperser}"
            flux_rows.append([target_id, disperser_label, *mc_results])

    except Exception as error:
        print(f"Error processing target {target_id}: {error}")

with open(halpha_fitting_dir / "ha_fluxes.csv", "w", newline="") as file:
    writer = csv.writer(file)
    writer.writerow(flux_header)
    writer.writerows(flux_rows)

time_1 = time()
time_diff = time_1 - time_0
print(f"Processing completed in {time_diff // 60} min {(time_diff - ((time_diff // 60)*60)):.2f} s")
