import numpy as np
import matplotlib.pyplot as plt
from astropy.table import Table 
from astropy.modeling import models,fitting
import re
from pathlib import Path
import pyneb as pn
import pandas as pd

plt.rcParams["text.usetex"] = True

class HalphaLineFittingandSFRS:

    """
    This class will calculate the densities of the targets from the 
    flux of both lines of the [SII]6716,31 doublet along with errors. 
    
    It will read in the redshift and raw spectroscopic data from a target combined with a NIRSpec 
    disperser (G140M, G235M, or G395M), and fit the data to a model with a Levenberg-Marquardt least-
    squared fitting algorithm. The model in question is a pair of Gaussians to model the doublet and
    a linear polynomial to model the continuum around the doublet.

    This class will use a Monte-Carlo to derive errors on the best estimates on the 
    fluxes and redshifts, with ~100-1000 realisations of each spectrum based on the EXCELS data.

    It will then use the [SII]6716,31 fluxes to calculate the electron density of the target using PyNeb's 
    S2.getTemDen() functionality.

    """

    @staticmethod
    def halpha_mask(redshift, wavelengths):
            #Cut out the area of the spectrum surrounding the Halpha line
            upper_lim = 6650*(1+redshift)
            lower_lim = 6450*(1+redshift)
            mask = (wavelengths < upper_lim) & (wavelengths > lower_lim)
            return mask

    @staticmethod
    def hbeta_mask(redshift, wavelengths):
            #Cut out the area of the spectrum surrounding the Hbeta line
            upper_lim = 4950*(1+redshift)
            lower_lim = 4750*(1+redshift)
            mask = (wavelengths < upper_lim) & (wavelengths > lower_lim)
            return mask

    HALPHA_WINDOW = (6450, 6650)
    HBETA_WINDOW = (4750, 4950)

    @staticmethod
    def line_in_spectrum(redshift, wavelengths, flux, window, min_overlap=0.9, max_bad=0.1):
        """True if the line window is sufficiently inside the spectrum and not
        badly affected by chip gaps / NaNs."""
        lower = window[0] * (1 + redshift)
        upper = window[1] * (1 + redshift)

        overlap = max(0, min(upper, np.max(wavelengths)) - max(lower, np.min(wavelengths)))
        if overlap / (upper - lower) < min_overlap:
            return False

        in_window = (wavelengths > lower) & (wavelengths < upper)
        window_flux = flux[in_window]
        if len(window_flux) == 0:
            return False

        bad = (window_flux == 0) | np.isnan(window_flux)
        return np.count_nonzero(bad) <= max_bad * len(window_flux)

    def __init__(self, file):

        filename = Path(file).name
        match = re.search(r"spec1d_(\d+)_(g\d+m)_", filename)

        if match is None:
            raise ValueError(f"Can't extract target ID and disperser from {filename}")
        
        self.target_id = int(match.group(1))
        self.disperser = match.group(2)

        #Linux path
        sii_fitting_dir = Path(__file__).resolve().parent
        catalogue_path = sii_fitting_dir / "excels_cat_internal_v2_0p5asec_120424_miri.fits"
        catalogue = Table.read(catalogue_path)

        #Windows path
        #catalogue = Table.read(r"C:\Users\drcla\OneDrive\MPhys Project\SII Fitting\excels_cat_internal_v2_0p5asec_120424_miri.fits")
        self.redshift = catalogue[catalogue["targetid"] == self.target_id]["z_excels_v1"][0]

        flux_data = np.loadtxt(file)
        self.wavelengths = flux_data[:,0]
        self.flux = 1e20 * flux_data[:,1] #Scale it up to improve fitter's numerical precision
        self.flux_err = 1e20 * flux_data[:,2]

        self.has_halpha = self.line_in_spectrum(self.redshift, self.wavelengths, self.flux, self.HALPHA_WINDOW)
        self.has_hbeta = self.line_in_spectrum(self.redshift, self.wavelengths, self.flux, self.HBETA_WINDOW)

        #Where each line's data comes from: this file, a file from another grating, or None
        self.halpha_source = Path(file) if self.has_halpha else None
        self.hbeta_source = Path(file) if self.has_hbeta else None

        self.valid = True

        #Nothing to fit in this grating
        if not (self.has_halpha or self.has_hbeta):
            print(f"Neither Halpha nor Hbeta in {self.disperser} for target {self.target_id}")
            self.valid = False
            return

        #Every file for this target that covers each line (this one included)
        this_file = Path(file).resolve()
        self.halpha_files = [this_file] if self.has_halpha else []
        self.hbeta_files = [this_file] if self.has_hbeta else []

        for other in this_file.parent.glob(f"spec1d_{self.target_id}_g*m_*"):
            other = other.resolve()
            if other == this_file or re.search(r"spec1d_(\d+)_(g\d+m)_", other.name) is None:
                continue

            other_data = np.loadtxt(other)
            other_wl, other_flux = other_data[:, 0], 1e20 * other_data[:, 1]

            if self.line_in_spectrum(self.redshift, other_wl, other_flux, self.HALPHA_WINDOW):
                self.halpha_files.append(other)
            if self.line_in_spectrum(self.redshift, other_wl, other_flux, self.HBETA_WINDOW):
                self.hbeta_files.append(other)

            #Pass only if both lines are covered by at least one grating
            #bool() of a list is False if the list is empty and True if it has anything in it.
            #bool(self.,_files) will be true if any file for any grating of the target could find a Halpha/beta line
        self.valid = bool(self.halpha_files) and bool(self.hbeta_files)
        if not self.valid:
            print(f"Target {self.target_id}: Either or both Halpha and Hbeta not found in any grating")
            return

        #Cut out the area of the spectrum surrounding the lines to get just the continuum
        halphamask = self.halpha_mask(self.redshift, self.wavelengths)
        hbetamask = self.hbeta_mask(self.redshift, self.wavelengths)
        continuum_mask = ~(halphamask|hbetamask)
        continuum_mask &= (np.isfinite(self.flux) & (self.flux != 0)
                           & np.isfinite(self.flux_err) & (self.flux_err > 0))
        continuum = self.flux[continuum_mask]

        #Residuals of estimated continuum subtracted spectra
        residual = continuum - np.median(continuum)
        #NMAD of residuals with normalisation constant assumed to be 1.4826
        nmad = 1.4826 * np.median(np.abs(residual - np.median(residual)))
        scale_factor = nmad / np.median(self.flux_err[continuum_mask])
        #Multiply flux errors by the scale factor
        self.flux_err = scale_factor * self.flux_err

    def spectrum_model(self, amp, sigma, redshift, cont_const, cont_lin, line):
        """Create a theoretical model of the spectrum around the hydrogen line
        as a Gaussian for the line and a linear function to model the 
        continuum.""" 
        continuum = models.Polynomial1D(1, c0 = cont_const, c1 = cont_lin)
        if line == "Ha":
            halpha = models.Gaussian1D(amplitude = amp, mean = 6563 * (1 + redshift), stddev = sigma)
            model = continuum + halpha
        elif line == "Hb":
            hbeta = models.Gaussian1D(amplitude = amp, mean = 4861 * (1 + redshift), stddev = sigma)
            model = continuum + hbeta

        return model

    def model_fit(self, line):
        """Use Astropy Lev-Mar Least Squares fitter to fit the model to the data"""
        if not self.valid:
            return 

        if (line == "Ha" and not self.has_halpha) or (line == "Hb" and not self.has_hbeta):
            return None
        
        if line == "Ha":
            mask = self.halpha_mask(self.redshift, self.wavelengths)
        elif line == "Hb":
            mask = self.hbeta_mask(self.redshift, self.wavelengths)

        #Drop chip-gap zeros, NaNs and unusable errors
        good = (np.isfinite(self.flux) & (self.flux != 0)
             & np.isfinite(self.flux_err) & (self.flux_err > 0))
        mask = mask & good

        fitter = fitting.LevMarLSQFitter(calc_uncertainties=True)
        #Initial guess of fit parameters
        initial_guess = self.spectrum_model(np.max(self.flux[mask]), 5 * (1 + self.redshift), self.redshift, np.median(self.flux[mask]) , 0, line = line)
        #Fit model to masked data
        fit_to_model = fitter(initial_guess, self.wavelengths[mask], self.flux[mask], weights = 1 / self.flux_err[mask], maxiter=1000)

        return fit_to_model, fitter

    def plot_fit(self, output_file):
        """Plot empirical data with resultant fitted data from Lev-Mar method"""
        if not self.valid:
            return

        if not self.has_halpha and not self.has_hbeta:
            return
        elif not self.has_halpha:
            mask = self.hbeta_mask(self.redshift, self.wavelengths)
        elif not self.has_hbeta:
            mask = self.halpha_mask(self.redshift, self.wavelengths)
        elif self.has_halpha and self.has_hbeta:
            mask = np.ones_like(self.wavelengths, dtype = bool)

        #Masks for just around the lines
        mask_alpha = self.halpha_mask(self.redshift, self.wavelengths)
        mask_beta = self.hbeta_mask(self.redshift, self.wavelengths)

        #Plot empirical data
        plt.plot(self.wavelengths[mask], self.flux[mask], color = "limegreen")
        #plt.errorbar(self.wavelengths[mask], self.flux[mask], yerr = self.flux_err[mask], color = "limegreen")
        plt.fill_between(self.wavelengths[mask], self.flux[mask] - self.flux_err[mask], 
                        self.flux[mask] + self.flux_err[mask], alpha=0.5, color = "limegreen") 
        
        #Plot fitted data
        fit_results_alpha = self.model_fit(line = "Ha")
        fit_results_beta = self.model_fit(line = "Hb")

        if fit_results_alpha is None and fit_results_beta is None:
            return

        if fit_results_alpha is not None:
            fitted_model_alpha = fit_results_alpha[0]

            #Expand wavelength data for less janky curve
            x_data = np.linspace(np.min(self.wavelengths[mask_alpha]), np.max(self.wavelengths[mask_alpha]), 1000)   
            fitted_data_alpha = fitted_model_alpha(x_data)

            plt.plot(x_data, fitted_data_alpha, color = "mediumpurple", label = r"$H\alpha$")

        if fit_results_beta is not None:
            fitted_model_beta = fit_results_beta[0]
        
            #Expand wavelength data for less janky curve
            x_data = np.linspace(np.min(self.wavelengths[mask_beta]), np.max(self.wavelengths[mask_beta]), 1000)   
            fitted_data_beta = fitted_model_beta(x_data)
        
            plt.plot(x_data, fitted_data_beta, color = "mediumblue", label = r"$H\beta$")

        plt.xlabel(r"Lab-frame wavelength ($\AA$)")
        plt.ylabel(r"Flux ($10^{-20}$erg/s/$cm^{-2}$/$\AA$)")
        plt.title(f"Target {self.target_id} \n with disperser {self.disperser}. z = {self.redshift:.3f}")
        plt.savefig(output_file)
        plt.legend()
        plt.close()

    def chi_squared_test(self, fit_to_model , line): 
        """Test the goodness of fit of the model to the data using a chi-squared test. 
        Reject if the reduced chi-squared is not within the set tolerance value of 1.0
        Test each line fit one at a time"""

        if line == "Ha" :
            mask = self.halpha_mask(self.redshift, self.wavelengths)
        elif line == "Hb":
            mask = self.hbeta_mask(self.redshift, self.wavelengths)

        #Drop chip-gap zeros, NaNs and unusable errors
        good = (np.isfinite(self.flux) & (self.flux != 0)
            & np.isfinite(self.flux_err) & (self.flux_err > 0))
        mask = mask & good

        observed_flux = self.flux[mask]
        fitted_flux = fit_to_model(self.wavelengths[mask])
        flux_err = self.flux_err[mask]

        residuals = (observed_flux - fitted_flux) / flux_err
        chi_squared = np.sum(residuals**2)

        number_of_data_points = len(observed_flux)
        number_of_free_parameters = sum(not (getattr(fit_to_model, name).tied or getattr(fit_to_model, name).fixed)
        for name in fit_to_model.param_names)

        degrees_of_freedom = number_of_data_points - number_of_free_parameters
        if degrees_of_freedom <= 0:
            return np.inf
    
        reduced_chi_squared = chi_squared / degrees_of_freedom

        return reduced_chi_squared 

    def compute_uncorrected_flux(self, amp, sigma):

        """Compute the uncorrected flux of the line from the area under the Gaussian"""

        flux = amp * sigma * np.sqrt(2 * np.pi)
        return flux

    def grating_correction(self, path_1, path_2):

        """Correct for flux variations in different gratings. If the g235m grating is 
        present for the target, normalise the other gratings to it.

        NB: If possible, grating 2 should be g235m and grating 1 should be the other two,
        we are scaling the gratings to match g235m
        """

        #Catch overlapping parts of spectra between gratings
        data_1 = np.loadtxt(path_1)
        data_2 = np.loadtxt(path_2)

        wavelengths_1, flux_1 = data_1[:,0], data_1[:,1]
        wavelengths_2, flux_2 = data_2[:,0], data_2[:,1]
        #Lower and upper limits of overlapping region
        lower_limit = max(np.nanmin(wavelengths_1), np.nanmin(wavelengths_2))
        upper_limit = min(np.nanmax(wavelengths_1), np.nanmax(wavelengths_2))

        #Ranges in each file that overlap with the other file being compared
        overlap_in_1 = data_1[(wavelengths_1 >= lower_limit) & (wavelengths_1 <= upper_limit)]
        overlap_in_2 = data_2[(wavelengths_2 >= lower_limit) & (wavelengths_2 <= upper_limit)]

        overlap_wavelengths_in_1 = overlap_in_1[:,0]
        overlap_wavelengths_in_2 = overlap_in_2[:,0]
        overlap_flux_in_1 = overlap_in_1[:,1]
        overlap_flux_in_2 = overlap_in_2[:,1]

        #Interpolate such that grating 2 now has fluxes at wavelengths that match
        #wavelengths in grating 1
        #Simple linear interpolation

        interp_flux_in_2 = np.interp(overlap_wavelengths_in_1, overlap_wavelengths_in_2, overlap_flux_in_2)
        #Mask to remove chip gaps and nans
        valid_mask = (np.isfinite(overlap_flux_in_1) & np.isfinite(interp_flux_in_2)
                      & (overlap_flux_in_1 != 0) & (interp_flux_in_2 != 0))
        

        #Compute scale factor for grating conversion
        #The flux ratio at each point will be slightly different, take the standard
        #error on mean as uncertainty

        scaling_dist = interp_flux_in_2[valid_mask] / overlap_flux_in_1[valid_mask]
        scale_factor = np.median(scaling_dist)
        #I don't know what the actual error should be - just guess the stddev
        scale_factor_err = np.std(scaling_dist)

        #flux in grating 1 scaled to match flux in grating 2
        corrected_flux_in_1 = scale_factor * overlap_flux_in_1[valid_mask]

        return corrected_flux_in_1, scale_factor_err, scale_factor

    





        





        







        
    