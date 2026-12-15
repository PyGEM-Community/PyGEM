"""
Python Glacier Evolution Model (PyGEM)

copyright © 2018 David Rounce <drounce@cmu.edu>

Distributed under the MIT license

Functions that didn't fit into other modules
"""

import argparse
import json

import numpy as np
import pandas as pd
from scipy.interpolate import interp1d

from pygem.setup.config import ConfigManager

# instantiate ConfigManager
config_manager = ConfigManager()
# read the config
pygem_prms = config_manager.read_config()


def str2bool(v):
    """
    Convert a string to a boolean.

    Accepts: "yes", "true", "t", "1" → True;
             "no", "false", "f", "0" → False.

    Raises an error if input is unrecognized.
    """
    if isinstance(v, bool):
        return v
    if v.lower() in ('yes', 'true', 't', '1', 'y'):
        return True
    elif v.lower() in ('no', 'false', 'f', '0', 'n'):
        return False
    else:
        raise argparse.ArgumentTypeError('Boolean value expected.')


def parse_period(period_str, date_format=None, delimiter=None):
    """
    parse a period string (e.g. '2000-01-01_2001-01-01') into two datetimes.
    requires a user-specified date_format (e.g. 'YYYY-MM-DD').

    Parameters
    ----------
    period_str : str
        period string to parse
    date_format : str, optional
        the date format to use for parsing (default: None, i.e., try to infer automatically)
    delimiter : str, optional
        the delimiter to use for splitting the period string (default: None, i.e., try common delimiters)
    Returns
    -------
    t1, t2 : pd.Timestamp
        the two parsed datetimes
    """

    if not date_format:
        raise ValueError("Period date_format must be provided (e.g. 'YYYY-MM-DD').")
    if not delimiter:
        raise ValueError("Period delimiter must be provided (e.g. '_').")

    # split and validate
    parts = [p.strip() for p in period_str.split(delimiter)]
    if len(parts) != 2:
        raise ValueError(f"Could not split '{period_str}' into two valid dates using '{delimiter}'.")

    # parse both parts
    try:
        t1 = pd.to_datetime(parts[0], format=date_format)
        t2 = pd.to_datetime(parts[1], format=date_format)
    except Exception as e:
        raise ValueError(f"Failed to parse '{period_str}' with format '{date_format}'") from e

    # ensure t2 > t1
    if t2 <= t1:
        raise ValueError(f"Invalid period '{period_str}': t2 ({t2.date()}) must be later than t1 ({t1.date()}).")

    return t1, t2


def annualweightedmean_array(var, dates_table):
    """
    Calculate annual mean of variable according to the timestep.

    Monthly timestep will group every 12 months, so starting month is important.

    Parameters
    ----------
    var : np.ndarray
        Variable with monthly or daily timestep
    dates_table : pd.DataFrame
        Table of dates, year, month, days_in_step, wateryear, and season for each timestep
    Returns
    -------
    var_annual : np.ndarray
        Annual weighted mean of variable
    """
    if pygem_prms['time']['timestep'] == 'monthly':
        dayspermonth = dates_table['days_in_step'].values.reshape(-1, 12)
        #  creates matrix (rows-years, columns-months) of the number of days per month
        daysperyear = dayspermonth.sum(axis=1)
        #  creates an array of the days per year (includes leap years)
        weights = (dayspermonth / daysperyear[:, np.newaxis]).reshape(-1)
        #  computes weights for each element, then reshapes it from matrix (rows-years, columns-months) to an array,
        #  where each column (each monthly timestep) is the weight given to that specific month
        var_annual = (var * weights[np.newaxis, :]).reshape(-1, 12).sum(axis=1).reshape(-1, daysperyear.shape[0])
        #  computes matrix (rows - bins, columns - year) of weighted average for each year
        #  explanation: var*weights[np.newaxis,:] multiplies each element by its corresponding weight; .reshape(-1,12)
        #    reshapes the matrix to only have 12 columns (1 year), so the size is (rows*cols/12, 12); .sum(axis=1)
        #    takes the sum of each year; .reshape(-1,daysperyear.shape[0]) reshapes the matrix back to the proper
        #    structure (rows - bins, columns - year)
        # If averaging a single year, then reshape so it returns a 1d array
        if var_annual.shape[1] == 1:
            var_annual = var_annual.reshape(var_annual.shape[0])
    elif pygem_prms['time']['timestep'] == 'daily':
        var_annual = var.mean(1)
    else:
        # var_annual = var.mean(1)
        assert 1 == 0, 'add this functionality for weighting that is not monthly or daily'
    return var_annual


def haversine_dist(grid_lons, grid_lats, target_lons, target_lats):
    """
    Compute haversine distances between each (lon_target, lat_target)
    and all (grid_lons, grid_lats) positions.

    Parameters:
    - grid_lons: (ncol,) array of longitudes from data
    - grid_lats: (ncol,) array of latitudes from data
    - target_lons: (n_targets,) array of target longitudes
    - target_lats: (n_targets,) array of target latitudes

    Returns:
    - distances: (n_targets, ncol) array of distances in km to each grid location for each target
    """
    R = 6371.0  # Earth radius in kilometers

    # Convert degrees to radians
    grid_lons = np.radians(grid_lons)[np.newaxis, :]  # (1, ncol)
    grid_lats = np.radians(grid_lats)[np.newaxis, :]
    target_lons = np.radians(target_lons)[:, np.newaxis]  # (n_targets, 1)
    target_lats = np.radians(target_lats)[:, np.newaxis]

    dlon = grid_lons - target_lons
    dlat = grid_lats - target_lats

    a = np.sin(dlat / 2.0) ** 2 + np.cos(target_lats) * np.cos(grid_lats) * np.sin(dlon / 2.0) ** 2
    c = 2 * np.arcsin(np.sqrt(a))

    return R * c  # (n_targets, ncol)


def interp1d_fill_gaps(x):
    """
    Interpolate valid (non-NaN) values in a 1D array using linear interpolation,
    without extrapolating from NaNs at the edges.

    Parameters:
    ----------
    x : ndarray
        A 1D array with possible NaN values to interpolate.

    Returns:
    -------
    x : ndarray
        The 1D array with interpolated values for the NaN entries, leaving the valid values unchanged.

    Notes:
    ------
    This function assumes that the input array `x` has evenly spaced data. It interpolates within the valid range of
    data and does not extrapolate beyond the first and last valid data points.
    """
    # Find valid (non-NaN) indices
    mask = ~np.isnan(x)

    # If there are fewer than 2 valid values, return the array as is (no interpolation possible)
    if mask.sum() < 2:
        return x

    # Indices of valid (non-NaN) values
    valid_indices = np.where(mask)[0]
    first, last = valid_indices[0], valid_indices[-1]  # Boundaries for valid range

    # Create the interpolation function based on valid indices
    interp_func = interp1d(
        valid_indices,
        x[mask],
        kind='linear',
        bounds_error=False,
        fill_value='extrapolate',
    )

    # Interpolate only within the valid range (avoid extrapolation beyond valid indices)
    x[first : last + 1] = interp_func(np.arange(first, last + 1))

    return x


def append_json(file_path, new_key, new_value):
    """
    Opens a JSON file, reads its content, adds a new key-value pair,
    and writes the updated data back to the file.

    :param file_path: Path to the JSON file
    :param new_key: The key to add
    :param new_value: The value to add
    """
    try:
        # Read the existing data
        with open(file_path, 'r') as file:
            data = json.load(file)

        # Ensure the JSON data is a dictionary
        if not isinstance(data, dict):
            raise ValueError('JSON file must contain a dictionary at the top level.')

        # Add the new key-value pair
        data[new_key] = new_value

        # Write the updated data back to the file
        with open(file_path, 'w') as file:
            json.dump(data, file)

    except FileNotFoundError:
        print(f"Error: The file '{file_path}' was not found.")
    except json.JSONDecodeError:
        print('Error: The file does not contain valid JSON.')
    except Exception as e:
        print(f'An unexpected error occurred: {e}')


def sample_calving_k(calving_k, calving_k_nmad, nsims, max_draws=100000):
    """
    Draw calving_k values for nsims simulations.

    Values are drawn from a normal distribution around calving_k with standard deviation
    calving_k_nmad and clipped to 0.001-5. Draws are repeated until the median of the values
    is within 0.001 of calving_k.

    Parameters
    ----------
    calving_k : float
        calibrated (or regional median) frontal ablation parameter
    calving_k_nmad : float
        normalized median absolute deviation of calving_k
    nsims : int
        number of simulations
    max_draws : int
        number of draws to try before giving up

    Returns
    -------
    numpy.ndarray of length nsims

    Raises
    ------
    ValueError
        if no draw has a median within 0.001 of calving_k after max_draws draws, for example when
        calving_k is outside 0.001-5 or calving_k_nmad is NaN
    """
    if nsims == 1:
        return np.array([calving_k])

    for _ in range(max_draws):
        calving_k_values = calving_k + np.random.normal(loc=0, scale=calving_k_nmad, size=nsims)
        calving_k_values[calving_k_values < 0.001] = 0.001
        calving_k_values[calving_k_values > 5] = 5
        if abs(np.median(calving_k_values) - calving_k) < 0.001:
            return calving_k_values

    raise ValueError(
        f'no calving_k values with a median within 0.001 of calving_k={calving_k} '
        f'(calving_k_nmad={calving_k_nmad}, nsims={nsims}) after {max_draws} draws'
    )
