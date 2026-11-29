import csv
from pathlib import Path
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

#Empty lists
flux_rows = []

#Headers for csv
flux_header = [
    "target_id",
    "disperser",
    "flux6716",
    "flux6716_err",
    "flux6731",
    "flux6731_err",
    "redshift",
    "redshift_err",
    "n_e",
    "n_e_err_upper",
    "n_e_err_lower",
    
]
files = sorted(input_dir.glob("spec1d_*.txt"))

for index, file_path in enumerate(sorted(input_dir.glob("spec1d_*.txt"))):
    try:
        line_fitter = HalphaLineFittingandSFRS(str(file_path))

        if line_fitter.valid:
            plot_path = plot_dir / f"{file_path.stem}.png"
            line_fitter.plot_fit(str(plot_path))


       #Quick diagnostics for each line this instance owns
        for line in ("Ha", "Hb"):
            fit_results = line_fitter.model_fit(line)
            if fit_results is None:
                continue
            fitted_model = fit_results[0]
            chisq = line_fitter.chi_squared_test(fitted_model, line)

            #Parameters: c0, c1, amplitude, mean, stddev
            amp, mean, sigma = fitted_model.parameters[2:]
            print(f"  {line}: reduced chi2 = {chisq:.2f} ")

    except Exception as error:
        print(f"Error processing file {file_path.name}: {error}")

    print(f"File no. {index + 1} out of {len(files)} processed.")

#with open("sii_fluxes.csv", "w", newline="") as file:
    #writer = csv.writer(file)
    #writer.writerow(flux_header)
    #writer.writerows(flux_rows)

time_1 = time()
print(f"Processing completed in {time_1 - time_0:.2f} seconds")
