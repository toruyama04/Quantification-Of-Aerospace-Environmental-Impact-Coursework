import airline_info as info
import numpy as np
import xarray as xr
import sys
import pandas as pd
import matplotlib.pyplot as plt
import cartopy.crs as ccrs
import cartopy.feature as cfeature
from pycontrails import Flight, MetDataset
from pycontrails.datalib.ecmwf import ERA5ARCO, model_levels
from pycontrails.models.cocip import Cocip
from pycontrails.models.humidity_scaling import ConstantHumidityScaling
from pycontrails.models.issr import ISSR
from pycontrails.models.ps_model import PSFlight
from pycontrails.physics import units
import pycontrails.datalib.ecmwf.arco_era5 as arco

IS_SAF_FUEL = True

subscript = ""
if IS_SAF_FUEL:
    subscript = "_saf"
else:
    subscript = "_jet"

""" TUTORIAL 1 """
def calc_LTO(ei_vec, fuel_flow_vec):
    """ full LTO cycle fuel burn and NOx emissions for single trip
        returns:
            fuel_burn: kg
            emissions: kg
    """
    
    fuel_burn = 0.0 # kg
    emissions = 0.0 # kg, including converting NOx from g/kg to kg/kg

    # Approach
    emissions += fuel_flow_vec[2] * (ei_vec[2] / 1000) * (4 * 60)
    fuel_burn += fuel_flow_vec[2] * (4 * 60)

    # Idle
    emissions += fuel_flow_vec[3] * (ei_vec[3] / 1000) * (26 * 60)
    fuel_burn += fuel_flow_vec[3] * (26 * 60)

    # Takeoff
    emissions += fuel_flow_vec[0] * (ei_vec[0] / 1000) * (0.7 * 60)
    fuel_burn += fuel_flow_vec[0] * (0.7 * 60)

    # Climb
    emissions += fuel_flow_vec[1] * (ei_vec[1] / 1000) * (2.2 * 60)
    fuel_burn += fuel_flow_vec[1] * (2.2 * 60)

    return fuel_burn, emissions

def cruise_mission(origin, destination, mach):
    """ finds distance and time for cruise 
        returns:
            distance: m
            time: s
    """

    lat1, lon1 = np.deg2rad(origin)
    lat2, lon2 = np.deg2rad(destination)

    # great circle distance
    dlon = np.abs(lon2 - lon1)
    distance = (info.earth_radius * np.arccos(np.sin(lat1) * np.sin(lat2) + np.cos(lat1) * np.cos(lat2) * np.cos(dlon))) * 1000 # m
    velocity = mach * np.sqrt((info.gamma * 8.314 * info.cruise_T) / info.mol_air) # m/s
    time = distance / velocity # s

    return distance, time

def cruise_fuel(ld_ratio, distance, time):
    """ estimate fuel burn and flow rate with Breguet Range eq 
        returns: 
            mass_f for cruise: kg
            cruise flow fuel rate: kg/s
    """

    cd = (9.81 * distance) / (ld_ratio * info.lhv * info.eta_o)

    # m_end: assume 100kg/pax, load factor 0.8, typical_seating 206, reserve_fuel 1000kg
    m_end = info.oem + (info.typical_seating * info.load_factor * info.pax_km) + info.reserve_fuel

    m_fuel = m_end * (np.exp(cd) - 1)
    cruise_ff_rate = m_fuel / time # kg/s

    if m_end + m_fuel > info.max_to_mass:
        print(f"current mass {m_end + m_fuel} exceeds maximum weight of {info.max_to_mass}!")

    if m_fuel + info.reserve_fuel > info.fuel_capacity:
        print(f"Required fuel {m_fuel + info.reserve_fuel}kg including reserve exceeds fuel capacity {info.fuel_capacity}kg")

    return m_fuel, cruise_ff_rate

def nox_EI(ei_vec, lto_ff, mach, cruise_temp, cruise_pressure, cruise_ff): #out ei_nox kg/kg
    """ estimating cruise EI_NOx with BFFM2 """

    theta_amb = cruise_temp / 288.15
    delta_amb = cruise_pressure / 101325

    lto_ff_ref = np.asarray(lto_ff, dtype=float)
    ei_ref = np.asanyarray(ei_vec, dtype=float)

    sort_idx = np.argsort(lto_ff_ref) # interp requires sorted
    lto_ff_ref = lto_ff_ref[sort_idx]
    ei_ref = ei_ref[sort_idx]

    sea_level_ff = (cruise_ff / 2) * (theta_amb**3.8 / delta_amb) * np.exp(0.2 * mach**2) # cruise ff was for 2 engines

    ei_nox_sl = np.exp(np.interp(np.log(sea_level_ff), np.log(lto_ff_ref), np.log(ei_ref)))

    ei_nox = (ei_nox_sl * np.sqrt(delta_amb**1.02 / theta_amb**3.3) * np.exp(-19 * (info.cruise_q - 0.0063))) / 1000

    return ei_nox

def nvPM_EI(ei_nvPM_mass, ei_nvPM_num, mach):
    """ estimates EI_nvPM for both mass and number with MEEM
        returns:
            ei_nvPM_mass: kg/kg
            ei_nvPM_num: #/kg
    """

    # STEP 1
    # finding total temperature t_t_alt, assuming h = 36089ft, derived from ISA temp relationships Table 1
    t_alt = 288.15 * 0.751865
    t_t_alt = t_alt * (1 + ((info.gamma - 1) / 2) * mach**2)

    # finding total pressure p_t_alt, derived from ISA pressure relationships Table 2
    p_alt = 101325 * 0.223361 * np.exp(-(info.cruise_alt_ft - 36089) / 20806)
    p_t_alt = p_alt * (1 + ((info.gamma - 1) / 2) * mach**2)**(info.gamma / (info.gamma - 1))

    # finding combustor inlet pressure p3_alt
    p3_alt = p_t_alt * (1 + info.cruise_pres_coef * (info.opr - 1))

    # finding combustor inlet temperature
    t3_alt = t_t_alt * (1 + (1 / info.cruise_comp_eta) * (np.pow((p3_alt / p_t_alt), (info.gamma - 1) / info.gamma) - 1))

    # STEP 2
    # find ground reference vals
    t3_gr = t3_alt
    p3_gr = info.p_amb * ((1 + info.cruise_comp_eta * ((t3_gr / info.t_amb) - 1)) ** (info.gamma / (info.gamma - 1)))

    # STEP 3
    # find ground reference thrust / nominally rated thrust
    f_gr__f00 = ((p3_gr / info.p_amb) - 1) / (info.opr - 1)
    thrust_ref = np.asarray(info.lto_thrust)
    ei_nvPM_mass_ref = np.asarray(ei_nvPM_mass)
    ei_nvPM_num_ref = np.asarray(ei_nvPM_num)
    sort_idx = np.argsort(thrust_ref)

    thrust_ref = thrust_ref[sort_idx]
    ei_nvPM_mass_ref = ei_nvPM_mass_ref[sort_idx]
    ei_nvPM_num_ref = ei_nvPM_num_ref[sort_idx]

    ei_mass_gr = np.interp(f_gr__f00, thrust_ref, ei_nvPM_mass_ref)
    ei_num_gr = np.interp(f_gr__f00, thrust_ref, ei_nvPM_num_ref)

    # STEP 4
    # find ei_mass and ei_num at altitude conditions, fixed enrichment factor EF = 1.1
    ei_nvPM_mass_cruise = (ei_mass_gr * ((p3_alt / p3_gr)**1.35) * (1.1**2.5))
    ei_nvPM_num_cruise = ei_nvPM_mass_cruise * (ei_num_gr / ei_mass_gr)

    ei_nvPM_mass_cruise /= 1e6 # kg/kg
    return ei_nvPM_mass_cruise, ei_nvPM_num_cruise

def annual_cruise_emissions(cruise_fuel_burn, ei_nox, ei_nvPM_mass, ei_nvPM_num):
    flights_a_year = 2 * 365 # assuming 1 round trips every day

    nox_single_flight = cruise_fuel_burn * ei_nox
    nvPM_mass_single_flight = cruise_fuel_burn * ei_nvPM_mass
    nvPM_num_single_flight = cruise_fuel_burn * ei_nvPM_num
    co2_single_flight = cruise_fuel_burn * info.ei_co2

    annual_fuel_burn = cruise_fuel_burn * flights_a_year
    annual_nox = nox_single_flight * flights_a_year
    annual_nvPM_mass = nvPM_mass_single_flight * flights_a_year
    annual_nvPM_num = nvPM_num_single_flight * flights_a_year
    annual_co2 = co2_single_flight * flights_a_year

    return annual_fuel_burn, annual_nox, annual_nvPM_mass, annual_nvPM_num, annual_co2

def addoutput1(annual_fuel_burn, annual_nox, annual_nvPM_mass, annual_nvPM_num, annual_co2):
    with open(f"Results_Advanced/numerical{subscript}.dat", "w") as file:
        # Total fuel burn + emissions of NOx, CO2, nvPM for one year

        file.write(f"annual total cruise fuel burn: {annual_fuel_burn:.3e} kg\n")
        file.write(f"annual total cruise NOx emissions: {annual_nox:.3e} kg\n")
        file.write(f"annual total cruise nvPM mass emissions: {annual_nvPM_mass:.3e} kg\n")
        file.write(f"annual total cruise nvPM num emissions: {annual_nvPM_num:.3e} particles\n")
        file.write(f"annual total cruise CO2 emissions: {annual_co2:.3e} kg\n")

""" TUTORIAL 2 """
def data_intake(target_path, baseline_path, pop_path, annual_nox):
    """ basic method requires scaling results to calculated annual nox """
    scaling = annual_nox / info.reference_nox # both in kg

    with np.load(target_path) as target, np.load(baseline_path) as baseline, xr.open_dataset(f"{pop_path}") as pop_data:
        reference_sfc_ozone = np.asarray(target["mean_sfc_O3"], dtype=np.float64) # mol/mol
        baseline_sfc_ozone = np.asarray(baseline["mean_sfc_O3"], dtype=np.float64)

        # pm2.5 in surface grid cell, averaged annually
        reference_sfc_pm25 = np.asarray(target["mean_sfc_PM"], dtype=np.float64) # mu g/m^3
        baseline_sfc_pm25 = np.asarray(baseline["mean_sfc_PM"], dtype=np.float64)

        # air mass in each cell, averaged annually
        air_mass_cell = np.asarray(target["mean_global_air_mass"], dtype=np.float64) # kg

        reference_ozone_cell = np.asarray(target["mean_global_O3"], dtype=np.float64) # kg, it says global but its per cell
        baseline_ozone_cell = np.asarray(baseline["mean_global_O3"], dtype=np.float64)

        cell_area = np.asarray(target["cs_area"], dtype=np.float64) # m^2

        population = pop_data["pop"].isel(time=0).values # data is per person per grid, check

        surface_ozone_ppbv_change = (reference_sfc_ozone - baseline_sfc_ozone) * scaling * 1e9 # convert from mol/mol to ppbv
        surface_pm25_change = (reference_sfc_pm25 - baseline_sfc_pm25) * scaling
        ozone_mass_change_cell = (reference_ozone_cell - baseline_ozone_cell) * scaling # kg per layer, per cell
    

    return surface_ozone_ppbv_change, surface_pm25_change, air_mass_cell, ozone_mass_change_cell, cell_area, population

def calc_burden(m_O3_change_cell):
    # we are finding the total change in global ozone in (Tg)
    return np.sum(m_O3_change_cell) / 1e9 # sum the differences in each cell and convert from (kg) to (Tg)

def calc_column(ozone_mass_change, cell_area):
    """ returns array of column density in molec/cm^2
        ozone specifically is in dobsen units
    """
    ozone_sum_over_level = np.sum(ozone_mass_change, axis=0) / cell_area # kg/m^2
    ozone_mole_sum = ozone_sum_over_level / 0.047998 # divide by ozone molar mass to get mol/m^2
    ozone_du = ozone_mole_sum / 4.4615e-4
    ozone_column_global_mean = np.average(ozone_du, weights=cell_area)
    return ozone_column_global_mean

def calc_exposure(concentration, population):
    total_population = np.sum(population)
    return np.sum(concentration * population) / total_population

def calc_GWP_nox(annual_nox):
    annual_nox_t = annual_nox / 1000
    nox_gwp = info.reference_gwp100_nox * annual_nox_t
    return nox_gwp # NOx impact as tonnes of CO2 with same RF over 100 years

def addoutput2(ozone_burden, ozone_column, climate_impact_nox):
    with open(f"Results_Advanced/numerical{subscript}.dat", "a") as file:

        file.write(f"Total change in global ozone: {ozone_burden:.3e} Tg\n")
        # file.write(f"Ozone column change: {ozone_column:.3e} DU\n")
        # file.write(f"Ozone exposure change: {ozone_exposure:.3e} ppbv\n")
        # file.write(f"PM2.5 exposure change: {pm25_exposure:.3e} µg/m³\n")
        file.write(f"Climate impact due to NOx GWP100: {climate_impact_nox:.3f} tCO2eq\n")

def plot_sfc_cs(grid_data,plot_data,label: str = 'Data'):
    # grid_data should be an xarray dataset, and can be created by running
    # grid_data = xr.open_dataset('GC_Output/c48_grid.nc')
    # plot_data must have dimensions [6, N, N] where N is the resolution of
    # the cubed-sphere grid (usually 48, a.k.a. a C48 grid)
    # label is optional
    cs_lons = grid_data['lon'].values
    cs_lats = grid_data['lat'].values
    # Generate a set of axes using a geographical projection
    f, ax = plt.subplots(1,1,figsize=(8,8),subplot_kw={'projection': ccrs.PlateCarree()})
    # Prepare to store the result of plotting each of the six faces
    im_vec = []
    clim = [np.inf,-np.inf]
    # Iterate over the six faces
    for i_f in range(6):
        # Plot just the data on this face, using this face's lat/lon data
        im = ax.pcolormesh(cs_lons[i_f,...],cs_lats[i_f,...],plot_data[i_f,...])
        im_vec.append(im)
        # If necessary, expand the color bar limits based on what was on this face
        im_clim = im.get_clim()
        clim[0] = min(clim[0],im_clim[0])
        clim[1] = max(clim[1],im_clim[1])
    # Make the color limits symmetrical
    clim = np.array([-1,1]) * np.max(np.abs(clim))
    # Update the color limits (and colormap) on each of the six faces
    for im in im_vec:
        im.set_cmap('RdBu_r')
        im.set_clim(clim)
    cb = plt.colorbar(im,ax=ax,orientation='horizontal')
    cb.set_label(label)
    ax.coastlines()
    return f, ax, im_vec, cb

def plot_fuel_burn(annual_fuel):
    lhr_lat_rad1, lhr_lon_rad2 = np.deg2rad(info.lhr)
    bos_lat_rad1, bos_lon_rad2 = np.deg2rad(info.bos)
    start = np.array([np.cos(lhr_lat_rad1) * np.cos(lhr_lon_rad2),np.cos(lhr_lat_rad1) * np.sin(lhr_lon_rad2),np.sin(lhr_lat_rad1),])
    end = np.array([np.cos(bos_lat_rad1) * np.cos(bos_lon_rad2),np.cos(bos_lat_rad1) * np.sin(bos_lon_rad2),np.sin(bos_lat_rad1),])
    angle = np.arccos(np.clip(np.dot(start, end), -1, 1))

    n = 20000
    t = (np.arange(n) + 0.5) / n
    points = (np.sin((1 - t) * angle)[:, None] * start + np.sin(t * angle)[:, None] * end) / np.sin(angle)

    lat = np.rad2deg(np.arctan2(points[:, 2], np.hypot(points[:, 0], points[:, 1])))
    lon = np.rad2deg(np.arctan2(points[:, 1], points[:, 0]))

    lat_edges = np.arange(-90, 91)
    lon_edges = np.arange(-180, 181)
    fuel_kg, _, _ = np.histogram2d(lat, lon, bins=(lat_edges, lon_edges), weights=np.full(n, annual_fuel / n),)

    lat_rad = np.deg2rad(lat_edges)
    area_km2 = (info.earth_radius**2 * np.deg2rad(1) * np.diff(np.sin(lat_rad))[:, None])
    fuel_density = fuel_kg / area_km2

    fig, ax = plt.subplots(figsize=(10, 5), subplot_kw={"projection": ccrs.PlateCarree()},)
    im = ax.pcolormesh(lon_edges, lat_edges, fuel_density, transform=ccrs.PlateCarree(), cmap="viridis",)
    ax.set_global()
    fig.colorbar(im, ax=ax, orientation="horizontal", label="Fuel burned (kg km⁻²)")
    fig.savefig("Results_Advanced/Fuelburn.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

""" TUTORIAL 3 """

def run_cocip(month):
    start = np.datetime64(f"2019-{month:02d}-01T00:00")
    flight_end = np.datetime64(f"2019-{month:02d}-01T06:33")
    met_end = (flight_end + pd.Timedelta("6h")).ceil("h")
    time = (str(start), str(met_end))
    
    era5_pl = ERA5ARCO(
        time=time,
        variables=Cocip.met_variables,
        pressure_levels=model_levels.model_level_reference_pressure(30_000, 40_000),
        cachestore=None,
    )
    met = era5_pl.open_metdataset()

    era5_sl = ERA5ARCO(
        time=time,
        variables=Cocip.rad_variables,
        pressure_levels=-1,
        cachestore=None,
    )
    rad = era5_sl.open_metdataset()
    met.data.load()
    rad.data.load();

    altitude_ft = 11000 / 0.3048
    fl = Flight(
        longitude=[info.lhr[1], info.bos[1]],
        latitude=[info.lhr[0], info.bos[0]],
        altitude_ft=[altitude_ft, altitude_ft],
        time=[start, flight_end],
        aircraft_type="A321",
        flight_id=f"LHR-BOS",
        origin="LHR",
        destination="BOS",
    ).resample_and_fill()
    cocip = Cocip(
        met=met,
        rad=rad,
        dt_integration="2min",
        max_age="6h",
        aircraft_performance=PSFlight(),
        humidity_scaling=ConstantHumidityScaling(rhi_adj=0.95),
    )
    fl = cocip.eval(fl)
    year = 2019
    
    prefix = f"Results_Advanced/cocip_{year}_{month:02d}"

    fl.dataframe.to_csv(f"{prefix}_flight.csv", index=False)

    if cocip.contrail is not None:
        cocip.contrail.to_csv(f"{prefix}_contrail.csv", index=False)

    ef = fl["ef"]

    ef_sum = float(ef.sum())

    pd.DataFrame([{
        "ef_j": ef_sum,
    }]).to_csv(f"{prefix}_summary.csv", index=False)

    return ef

def load_contrails_ef():
    ef = []
    for month in range(1, 13):
        path = f"Results_Advanced/cocip_data/cocip_2019_{month:02d}_summary.csv"
        summary = pd.read_csv(path)
        if "ef_j" not in summary.columns or len(summary) != 1:
            raise ValueError(f"{path}: expected exactly one row with an ef_j column")
        value = float(summary["ef_j"].iloc[0])
        if not np.isfinite(value):
            raise ValueError(f"{path}: ef_j must be finite")
        ef.append(value)
    return np.array(ef)

def calc_contrails_impacts(ef):
    # tCO2eq = (EF_contrail * (ERF/RF)) / AGWP_CO2,100 * A_earth * S_in_year
    erf_rf = 0.42 # given
    agwp_CO2_100 = 8.8e-14 # per year
    a_earth = 5.101e14
    s_in_year = 365 * 24 * 60 * 60

    co2e_per_flight = (np.sum(ef) * erf_rf) / (agwp_CO2_100 * a_earth * s_in_year)
    total_CO2eq_tonnes = np.sum(co2e_per_flight / 1000)

    flight_count = len(ef)
    frac_net_cooling = np.count_nonzero(ef < 0) / flight_count
    frac_net_warming = np.count_nonzero(ef > 0) / flight_count
    return total_CO2eq_tonnes, frac_net_cooling, frac_net_warming

def addoutput3(climate_impact_contrails, frac_cooling, frac_warming):
    with open(f"Results_Advanced/numerical{subscript}.dat", "a") as file:
        file.write(f"Fraction of sampled flights producing net cooling contrail: {frac_cooling * 100:.2f}%\n")
        file.write(f"Fraction of sampled flights producing net warming contrail: {frac_warming * 100:.2f}%\n")
        file.write(f"Climate impact due to contrails for sampled flights: {climate_impact_contrails:.3f} tCO2eq\n")

""" TUTORIAL 4 """
def mortalities(mean_ozone_exposure, mean_pm25_exposure, population):
    # affected population
    pop = population * 0.65

    """ PM2.5 """
    # EPA - 1% per 1mu g/m^3 for 30+, rr = exp(beta * Delta C)
    # relative risk per grid cell based on EPA, assuming beta = ln(1.01) = 0.01
    rr_pm = np.exp(0.01 * mean_pm25_exposure)

    # all cause mortality rate - fraction of ppl in age cohort who die every year
    all_cause = 0.007

    # assume baseline is equal to matched so del_X_base = 0
    # change in incidence
    more_pm25_deaths_per_year = np.sum(pop * all_cause * (rr_pm - 1))

    """ Ozone """
    beta = np.log(1.14) / 10.0
    rr_oz = np.exp(beta * mean_ozone_exposure)
    all_cause = 490 / 1000000
    more_ozone_deaths_per_year = np.sum(population * all_cause * (rr_oz - 1))
    return more_pm25_deaths_per_year, more_ozone_deaths_per_year

def monetary_impact(combined_deaths, tco2, tnox, tcontrail):
    """ AIR QUALITY """
    vsl = 7.4e6

    # ratio of deflators, how much the us dollar is worth now as it was then
    d_2026 = 337.476
    d_2006 = 201.900

    # ratio of gdp
    rgdp_2026 = 71909
    rgdp_2006 = 54886

    elasticity = 0.7

    ratio_uk = ((53993 / 76931)**0.7) * 0.77
    ratio_euro = ((55087 / 76931)**0.7) * 0.92
    vsl_2026 = vsl * (d_2026 / d_2006) * (rgdp_2026 / rgdp_2006)**elasticity
    aq_monetary_usd = vsl_2026 * combined_deaths
    aq_monetary_uk = vsl_2026 * ratio_uk * combined_deaths
    aq_monetary_euro = vsl_2026 * ratio_euro * combined_deaths

    """ CLIMATE """
    climate_monetary = 226.0 * (tco2 + tnox + tcontrail)
    return aq_monetary_usd, aq_monetary_uk, aq_monetary_euro, climate_monetary

def seat_km_cost(environmental_cost, distance):
    ask = info.typical_seating * (distance / 1000) * (2 * 365)
    cost_per_seat = environmental_cost / ask
    return cost_per_seat

def addoutput4(ozone_mortalities, pm25mortalities, aq_usd, aq_uk, aq_euro, climate_monetary, cost_per_seat):
    with open(f"Results_Advanced/numerical{subscript}.dat", "a") as file:
        file.write(f"Total number of Ozone mortalities worldwide: {ozone_mortalities:.3g}\n")
        file.write(f"Total number of PM2.5 mortalities worldwide: {pm25mortalities:.3g}\n")
        # file.write(f"Total monetary value of the environmental impacts, by air quality ${aq_usd:,.2f}, £{aq_uk:,.2f}, €{aq_euro:,.2f}\n")
        # file.write(f"Total monetary value of the environmental impacts, by climate ${climate_monetary:,.2f}, £{(climate_monetary * 0.77):,.2f}, €{(climate_monetary * 0.92):,.2f}\n")
        # file.write(f"Cost per seat-km ${cost_per_seat:,.2f}, £{(cost_per_seat * 0.77):,.2f}, €{(cost_per_seat * 0.92):,.2f}\n")
        file.write(f"Total monetary value of the impacts, by air quality ${aq_usd:,.2f}\n")
        file.write(f"Total monetary value of the impacts, by climate ${climate_monetary:,.2f}\n")
        file.write(f"Cost per seat-km ${cost_per_seat:,.2f}\n")

""" MAIN STUFF """
def main(arg = [str]):
    path_to_data = arg[1]

    """ TUTORIAL 1 - total fuel burn, emissions of NOx, nvPM """ 
    fuel_burn, emission = calc_LTO(info.lto_stats[1], info.lto_stats[0]) # not required for basic
    cruise_distance, cruise_time = cruise_mission(info.lhr, info.bos, info.cruise_M)
    cruise_fuel_burn, cruise_ff_rate = cruise_fuel(info.cruise_ld, cruise_distance, cruise_time) # for both engines
    ei_nox = nox_EI(info.lto_stats[1], info.lto_stats[0], info.cruise_M, info.cruise_T, info.cruise_p, cruise_ff_rate)
    ei_nvPM_mass, ei_nvPM_num = nvPM_EI(info.lto_stats[2], info.lto_stats[3], info.cruise_M)
    if IS_SAF_FUEL:
        ei_nox *= 0.95
        ei_nvPM_mass /= 2
        ei_nvPM_num /= 2
    year_m_fuel, year_nox, year_nvpmm, year_nvpmn, year_co2 = annual_cruise_emissions(cruise_fuel_burn, ei_nox, ei_nvPM_mass, ei_nvPM_num)
    addoutput1(year_m_fuel, year_nox, year_nvpmm, year_nvpmn, year_co2)

    """ TUTORIAL 2 - total change in global ozone (Tg), climate impact due to NOx and CO2 (tCO2 eq) """
    # we have a baseline emissions file "base_data_v2.npz"
    # we have a flight emissions file "atlantic_data_v2.npz" with assumed 28.1 Gg NOx emitted, NO2 mass basis
    # i use the two files to find global ozone change, have to scale the nox emissions to the nox i calculated before

    sfc_o3_ppbv_change, sfc_pm25_change, m_air_cell, m_O3_change_cell, cell_area, pop = data_intake(f"{path_to_data}/atlantic_data_v2.npz", f"{path_to_data}/base_data_v2.npz", f"{path_to_data}/Population_2015_c48.nc", year_nox)
    if IS_SAF_FUEL:
        sfc_pm25_change /= 2

    # generate plots
    with xr.open_dataset(f"{path_to_data}/c48_grid.nc4") as grid:
        fig, _, _, _ = plot_sfc_cs(grid, sfc_o3_ppbv_change * 1_000, label="Surface ozone change (pptv)")
        fig.savefig("Results_Advanced/Ozone.png", dpi=300, bbox_inches="tight")
        plt.close(fig)

        fig, _, _, _ = plot_sfc_cs(grid, sfc_pm25_change * 1_000, label="Surface PM2.5 change (ng/m³)")
        fig.savefig("Results_Advanced/PM.png", dpi=300, bbox_inches="tight")
        plt.close(fig)
    plot_fuel_burn(year_m_fuel)

    # find total ozone burden change, change in column ozone, mean exposure in population weighted mean
    total_ozone_change = calc_burden(m_O3_change_cell)
    ozone_column_change = calc_column(m_O3_change_cell, cell_area)
    # mean_exposure_ozone_change = calc_exposure(sfc_o3_ppbv_change, pop) # ppbv
    # mean_exposure_pm25_change = calc_exposure(sfc_pm25_change, pop) # mug/m^3

    # find climate impact due to NOx in reference to the GWP_100
    climate_impact_nox = calc_GWP_nox(year_nox)
    addoutput2(total_ozone_change, ozone_column_change, climate_impact_nox)

    """ TUTORIAL 3 """
    # ignore run_cocip() after generating initial results cause it takes forever
    ef = load_contrails_ef()

    climate_impact_contrails, frac_cooling, frac_warming = (calc_contrails_impacts(ef))
    addoutput3(climate_impact_contrails, frac_cooling, frac_warming)

    """ TUTORIAL 4 """
    pm25_deaths, ozone_deaths = mortalities(sfc_o3_ppbv_change, sfc_pm25_change, pop)
    aq_monetary_usd, aq_monetary_uk, aq_monetary_euro, climate_monetary = monetary_impact(pm25_deaths + ozone_deaths, year_co2 / 1000, climate_impact_nox, climate_impact_contrails)
    cost_per_seat = seat_km_cost(aq_monetary_usd + climate_monetary, cruise_distance)
    addoutput4(ozone_deaths, pm25_deaths, aq_monetary_usd, aq_monetary_uk, aq_monetary_euro, climate_monetary, cost_per_seat)

if __name__ == "__main__":
    main(sys.argv)
