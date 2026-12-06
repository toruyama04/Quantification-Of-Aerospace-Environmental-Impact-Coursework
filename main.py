import airline_info as info
import numpy as np
import xarray as xr
import sys


verbose = True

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

    if verbose:
        print(f"\t LTO fuel burn: {fuel_burn:.3f} kg \n\t LTO emissions: {emissions:.3f} kg")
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

    if verbose:
        print(f"\t Velocity: {velocity:.2f} m/s | Cruise distance: {distance:.2f} m | Cruise time: {time:.2f} s")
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

    if verbose:
        print(f"\t Cruise fuel mass (both engines): {m_fuel:.2f} kg | Cruise Fuel Flow rate: {cruise_ff_rate:.4f} kg/s")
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

    if verbose:
        print(f"\t EI_NOx at cruise: {ei_nox:.6e} kg/kg")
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
    if verbose:
        print(f"\t EI_nvPM_mass_cruise: {ei_nvPM_mass_cruise} | EI_nvPM_num_cruise: {ei_nvPM_num_cruise}")
    return ei_nvPM_mass_cruise, ei_nvPM_num_cruise

def cruise_emissions(cruise_fuel_burn, ei_nox, ei_nvPM_mass, ei_nvPM_num):
    flights_a_year = 2 * 2 * 365 # assuming 2 round trips every day

    nox_single_flight = cruise_fuel_burn * ei_nox
    nvPM_mass_single_flight = cruise_fuel_burn * ei_nvPM_mass
    nvPM_num_single_flight = cruise_fuel_burn * ei_nvPM_num

    annual_fuel_burn = cruise_fuel_burn * flights_a_year
    annual_nox = nox_single_flight * flights_a_year
    annual_nvPM_mass = nvPM_mass_single_flight * flights_a_year
    annual_nvPM_num = nvPM_num_single_flight * flights_a_year

    with open("Results_Basic/numerical.dat", "w") as file:
        file.write(f"total fuel burn: {annual_fuel_burn:.3e} kg\n")
        file.write(f"total NOx emissions: {annual_nox:.3e} kg\n")
        file.write(f"total nvPM mass emissions: {annual_nvPM_mass:.3e} kg\n")
        file.write(f"total nvPM num emissions: {annual_nvPM_num:.3e} particles\n")

    return annual_nox, annual_fuel_burn

""" TUTORIAL 2 """
def calc_waypoints(start, end, N): # not required for basic
    """ find waypoints along the flight path: equator-crossing point
        returns
            vector or positions: [(lat,lon)] in degrees
    """
    pass

def grid_mission(): # not required for basic
    """ create the 4D grid """
    pass

def data_intake(target_path, baseline_path, pop_path, annual_nox):
    """ basic method requires scaling results to calculated annual nox """
    scaling = annual_nox / info.reference_nox

    with np.load(target_path) as target, np.load(baseline_path) as baseline, xr.open_dataset(f"{pop_path}") as pop_data:
        simulated_sfc_ozone = np.asarray(target["mean_sfc_O3"], dtype=np.float64) # mol/mol
        baseline_sfc_ozone = np.asarray(baseline["mean_sfc_O3"], dtype=np.float64)

        simulated_sfc_pm25 = np.asarray(target["mean_sfc_PM"], dtype=np.float64) # mug/m^3
        baseline_sfc_pm25 = np.asarray(baseline["mean_sfc_PM"], dtype=np.float64)

        global_air_mass = np.asarray(target["mean_global_air_mass"], dtype=np.float64) # kg

        simulated_global_ozone = np.asarray(target["mean_global_O3"], dtype=np.float64) # kg, it says global but its per cell
        baseline_global_ozone = np.asarray(baseline["mean_global_O3"], dtype=np.float64)

        cell_area = np.asarray(target["cs_area"], dtype=np.float64) # m^2

        population = pop_data["pop"].isel(time=0).values # data is per person per grid, check

    return {
        "surface_ozone_ppbv_change": (simulated_sfc_ozone - baseline_sfc_ozone) * scaling * 1e9, # convert from mol/mol to ppbv
        "surface_pm25_change": (simulated_sfc_pm25 - baseline_sfc_pm25) * scaling,
        "global_air_mass": global_air_mass,
        "global_ozone_mass_change": (simulated_global_ozone - baseline_global_ozone) * scaling, # per layer, per cell
        "cell_area": cell_area,
        "population": population,
    }

def calc_burden(mass_change_per_cell):
    return np.sum(mass_change_per_cell) / 1e6 # sum the species change in each cell, then convert to Gg from kg

    # advanced: define VMR as mol/mol of dry air or account for molar mass of air should include water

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
    """
    """
    total_population = np.sum(population)
    return np.sum(concentration * population) / total_population

def calc_GWP(annual_fuel_burn, annual_nox):
    # radiative forcing from NOx / radiative forcing from CO2  
    pass

def add2output(ozone_burden, ozone_column, ozone_exposure, pm25_exposure):
    with open("Results_Basic/numerical.dat", "a") as file:
        file.write(f"Ozone burden change: {ozone_burden:.3e} Gg\n")
        file.write(f"Ozone column change: {ozone_column:.3e} DU\n")
        file.write(f"Ozone exposure change: {ozone_exposure:.3e} ppbv\n")
        file.write(f"PM2.5 exposure change: {pm25_exposure:.3e} µg/m³\n")


def main(arg = [str]):
    path_to_data = arg[1]
    print(path_to_data)

    # TUTORIAL 1 - total fuel burn, emissions of NOx, nvPM
    if verbose: print("Tutorial 1")

    fuel_burn, emission = calc_LTO(info.lto_stats[1], info.lto_stats[0]) # not required for basic
    cruise_distance, cruise_time = cruise_mission(info.lhr, info.bos, info.cruise_M)
    cruise_fuel_burn, cruise_ff_rate = cruise_fuel(info.cruise_ld, cruise_distance, cruise_time) # for both engines
    ei_nox = nox_EI(info.lto_stats[1], info.lto_stats[0], info.cruise_M, info.cruise_T, info.cruise_p, cruise_ff_rate)
    ei_nvPM_mass, ei_nvPM_num = nvPM_EI(info.lto_stats[2], info.lto_stats[3], info.cruise_M)
    annual_nox, annual_fuel_burn = cruise_emissions(cruise_fuel_burn, ei_nox, ei_nvPM_mass, ei_nvPM_num)

    # TUTORIAL 2 - total change in global ozone (Tg), climate impact due to NOx and CO2 (tCO2 eq)

    """ If I wanted to make my own GEOShChem sim 
            create waypoints
            create 4D grid
            define NOx and other emissions to grid
    """
    # here, we use pre-defined data which are maps of surface ozone and surface pm25 based on pre-defined nox grid data
    # still need to extract relevant data from maps and scale them to fit our calculated annual nox
    #   the function returns the change in surface ozone/pm25, global air/ozone mass, cell area
    response = data_intake(f"{path_to_data}/atlantic_data_v2.npz", f"{path_to_data}/base_data_v2.npz", f"{path_to_data}/Population_2015_c48.nc", annual_nox)

    # find total ozone burden change
    ozone_burden_change = calc_burden(response["global_ozone_mass_change"])

    # find change in column ozone (should be small)
    ozone_column_change = calc_column(response["global_ozone_mass_change"], response["cell_area"])

    # find mean exposure in population weighted mean
    mean_exposure_ozone_change = calc_exposure(response["surface_ozone_ppbv_change"], response["population"]) # ppbv
    mean_exposure_pm25_change = calc_exposure(response["surface_pm25_change"], response["population"]) # mug/m^3

    # find radiative forcing with GWP_100


    # TUTORIAL 3


    # TUTORIAL 4

    add2output(ozone_burden_change, ozone_column_change, mean_exposure_ozone_change, mean_exposure_pm25_change)

if __name__ == "__main__":
    main(sys.argv)

