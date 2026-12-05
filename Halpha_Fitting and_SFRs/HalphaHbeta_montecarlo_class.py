import numpy as np
import matplotlib.pyplot as plt
from astropy.table import Table 
from astropy.modeling import models,fitting
from astropy.cosmology import LambdaCDM
import astropy.units as u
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

    def compute_flux(self, amp, sigma):

        """Compute the flux of the line from the area under the Gaussian"""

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
        #The systematic error on the scale factor is around 8%
        scale_factor_err = 0.08 * scale_factor

        #flux in grating 1 scaled to match flux in grating 2
        corrected_flux_in_1 = scale_factor * overlap_flux_in_1[valid_mask]

        return corrected_flux_in_1, scale_factor_err, scale_factor

    def absorption_correction(self, obs_ha_flux, obs_hb_flux):
        """Apply stellar absorption correction factors from Stanton+26
        
        These fluxes should be grating corrected"""

        corr_ha_flux = 1.001 * obs_ha_flux
        corr_hb_flux = 1.009 * obs_hb_flux

        return corr_ha_flux, corr_hb_flux
    
    def dust_correction(self, obs_ha_flux, obs_hb_flux):

        """Correct the hydrogen fluxes for dust extinction, 
        starting from the theoretical ratio Ha/Hb = 2.86.
        
        These fluxes should be grating and absorption corrected"""

        #Intrinsic flux ratio
        Ha_Hb_intr = 2.86
        #Extinction ratio of Ha to Hb (magnitudes) Cardelli 1989 Milky Way dust curve (check paper)
        A_Ha_A_hb = 1.424
        #Observed flux ratio (R)
        R = obs_ha_flux / obs_hb_flux
        #Extinction at Halpha
        A_Ha = 5.9 * np.log10(R / 2.86)
        A_Hb = 1.424 * A_Ha

        #Adjust observed fluxes for dust extinction
        intr_Ha_flux = obs_ha_flux * 10 ** (0.4*A_Ha)
        intr_Hb_flux = obs_hb_flux * 10 ** (0.4*A_Hb)

        return intr_Ha_flux, intr_Hb_flux

    def get_sfr(self, intr_Ha_flux):

        """Calculate the SFR from the dust & absorption corrected Halpha luminosity"""

        #Need to specify the cosmology to accurately compute the distance
        cosmology = LambdaCDM(H0=70 * u.km / u.s / u.Mpc, Tcmb0=2.7 * u.K, Om0=0.3, Ode0 = 0.7)

        lumin_distance = cosmology.luminosity_distance(self.redshift).to(u.cm)
        #Remember flux units at present are 10^20 erg/s/cm^-2
        Ha_lumin = 4 * np.pi * lumin_distance ** 2 * intr_Ha_flux / 1e20
        #Use luminosity - SFR relation from Scholte+25
        sfr_Ha = 3.236e-42 * Ha_lumin

        return sfr_Ha

    def line_arrays(self, line):
        """Wavelengths, flux and error around one line, with chip gaps/NaNs removed
        (same 'good' selection as model_fit, so realisations never contain NaNs)"""
        if line == "Ha":
            mask_function = self.halpha_mask
        elif line == "Hb":
            mask_function = self.hbeta_mask
        else:
            raise ValueError(f"Line isn't inputted correctly, you silly goose.")
    
        good = (np.isfinite(self.flux) & (self.flux != 0)
                & np.isfinite(self.flux_err) & (self.flux_err > 0))
        mask = mask_function(self.redshift, self.wavelengths) & good
        return self.wavelengths[mask], self.flux[mask], self.flux_err[mask]

    def monte_carlo(self, hb_fitter=None, no_realisations=500, apply_absorption=True):
        """Perform the analysis over numerous realisations to get uncertainties.

        self supplies the Halpha spectrum. hb_fitter supplies the Hbeta spectrum, for targets
        where the lines are in different gratings. Leave it as None (or pass self) when both
        lines are in this fitter's own file.

        Each realisation:
          1. perturb each line's spectrum by its flux errors and refit
          2. (optional) perturb each line's flux by its grating scale factor uncertainty
          3. stellar absorption correction, then dust correction, then SFR
        """

        if hb_fitter is None:
            hb_fitter = self

        if not (self.valid and hb_fitter.valid):
            return None

        #Initial fit of each line, from the fitter that actually holds that line
        fit_results_a = self.model_fit(line = "Ha")
        fit_results_b = hb_fitter.model_fit(line = "Hb")

        if fit_results_a is None or fit_results_b is None:
            return None

        model_guess_a, fitter_a = fit_results_a
        model_guess_b, fitter_b = fit_results_b

        #Check chi-squared of each fit (against its own spectrum) before going through with the Monte Carlo
        reduced_chi_squared_a = self.chi_squared_test(model_guess_a, line = "Ha")
        reduced_chi_squared_b = hb_fitter.chi_squared_test(model_guess_b, line = "Hb")
        print(f"Target {self.target_id}: Halpha ({self.disperser}) reduced chi-squared = {reduced_chi_squared_a:.2f}, "
              f"Hbeta ({hb_fitter.disperser}) reduced chi-squared = {reduced_chi_squared_b:.2f}")

        if reduced_chi_squared_a > 2.0 or reduced_chi_squared_b > 2.0:
            print(f"Chi-squared test failed for target {self.target_id}.")
            return None

        wavelengths_alpha, flux_alpha, flux_err_alpha = self.line_arrays("Ha")
        wavelengths_beta, flux_beta, flux_err_beta = hb_fitter.line_arrays("Hb")

        fluxha_gauss_dist = np.full(no_realisations, np.nan)
        redshift_gauss_dist = np.full(no_realisations, np.nan)
        sfr_gauss_dist = np.full(no_realisations, np.nan)

        #Run MC
        for i in range(no_realisations):
            realisation_alpha = np.random.normal(loc = flux_alpha, scale = flux_err_alpha)
            realisation_beta = np.random.normal(loc = flux_beta, scale = flux_err_beta)

            try:
                fit_to_model_alpha = fitter_a(model_guess_a.copy(), wavelengths_alpha, realisation_alpha, weights = 1 / flux_err_alpha, maxiter=100)
                fit_to_model_beta = fitter_b(model_guess_b.copy(), wavelengths_beta, realisation_beta, weights = 1 / flux_err_beta, maxiter=100)
            except Exception:
                #Leave this realisation as NaN, the nan-aware statistics below ignore it
                continue

            amp_ha, mean_ha, sigma_ha = fit_to_model_alpha.parameters[2:]
            amp_hb, mean_hb, sigma_hb = fit_to_model_beta.parameters[2:]

            ha_uncorr_flux = amp_ha * sigma_ha * np.sqrt(2 * np.pi)
            hb_uncorr_flux = amp_hb * sigma_hb * np.sqrt(2 * np.pi)

            #Grating scale factor uncertainty - relative scale error = 8%
            ha_uncorr_flux = ha_uncorr_flux * np.random.normal(1.0, 0.08)
            hb_uncorr_flux = hb_uncorr_flux * np.random.normal(1.0, 0.08)

            #Observed -> absorption corrected -> dust corrected
            if apply_absorption:
                ha_uncorr_flux, hb_uncorr_flux = self.absorption_correction(ha_uncorr_flux, hb_uncorr_flux)
            with np.errstate(invalid = "ignore", divide = "ignore"):
                ha_intr_flux, hb_intr_flux = self.dust_correction(ha_uncorr_flux, hb_uncorr_flux)

            #Convert to SFR (get_sfr may return an astropy Quantity, keep just the number)
            sfr_ha = self.get_sfr(ha_intr_flux)
            sfr_ha = getattr(sfr_ha, "value", sfr_ha)

            sfr_gauss_dist[i] = sfr_ha
            fluxha_gauss_dist[i] = ha_intr_flux
            redshift_gauss_dist[i] = mean_ha / 6563 - 1

        n_good = np.count_nonzero(np.isfinite(sfr_gauss_dist))
        if n_good == 0:
            print(f"Target {self.target_id}: no successful Monte Carlo realisations")
            return None
        print(f"Target {self.target_id}: {n_good}/{no_realisations} realisations usable")

        #Take medians and errors from distributions
        fluxha = np.nanmedian(fluxha_gauss_dist)
        fluxha_error_upper = np.nanpercentile(fluxha_gauss_dist, 84) - fluxha
        fluxha_error_lower = fluxha - np.nanpercentile(fluxha_gauss_dist, 16)
        fluxha_error = (fluxha_error_upper + fluxha_error_lower) / 2

        redshift = np.nanmedian(redshift_gauss_dist)
        redshift_error_upper = np.nanpercentile(redshift_gauss_dist, 84) - redshift
        redshift_error_lower = redshift - np.nanpercentile(redshift_gauss_dist, 16)
        redshift_error = (redshift_error_upper + redshift_error_lower) / 2

        sfr = np.nanmedian(sfr_gauss_dist)
        sfr_error_upper = np.nanpercentile(sfr_gauss_dist, 84) - sfr
        sfr_error_lower = sfr - np.nanpercentile(sfr_gauss_dist, 16)

        print(f"SFR = {sfr} + {sfr_error_upper} -{sfr_error_lower} solar masses yr^-1")

        return (fluxha, fluxha_error,
                redshift, redshift_error, sfr, sfr_error_upper, sfr_error_lower)