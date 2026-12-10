# Airline Info

# Airbus A321neo
max_to_mass = 97000  # kg
oem = 52000            # kg
fuel_capacity = 26300  # kg
typical_seating = 206  # 16J + 190Y
wingspan = 35.8        # m
load_factor = 0.8
pax_km = 100           # kg
reserve_fuel = 1000    # kg

# LHR -> BOS (lat, long)
lhr = (51.477500, -0.461389) # 51d28'39" N 000d27'41" W
bos = (42.363056, -71.006389) # 42d21'47" N 071d00'23" W

# engine: Pratt & Whitney PW1130G-JM with TALON X, Block-D combustor x2
# ICAO EDB UID: 01P22PW165, Bypass ratio: 11.6, OPR: 38.1, Rated thrust: 147.3 kN, Test date: 2020-01-21
range = 7400           # km
cruise_alt = 11        # km
cruise_alt_ft = 36089  # ft
cruise_ld = 20
cruise_ceiling = 40000 # ft
cruise_M = 0.78
cruise_T = 216.65      # K
cruise_p = 22632       # Pa
cruise_q = 0           # kg/kg, specific humidity
cruise_comp_eta = 0.88
cruise_pres_coef = 0.95
opr = 38.1
rated_thrust = 147.3   # kN
eta_o = 0.3            # overall efficiency

# LTO           T (0.7)  C (2.2)  A (4)    I (26)
lto_stats = [[1.023,   0.839,   0.278,   0.099],    # FF   kg/s   total 375kg
             [28.88,   22.01,   10.79,   5.74],     # NOx  g/kg   total 5.284kg
             [37.7,    31.4,    0.4,     2.7],      # nvPM mg/kg  total 5539mg
             [3.12e14, 4.01e14, 4.07e13, 3.25e14]]  # nvPM #/kg   total 1.11e17

lto_thrust = [1.00,    0.85,    0.30,    0.07]

# Other
earth_radius = 6378 # km
tropo_temp_k = 216.65 # K
gamma = 1.4 
t_amb = 288.15    # K (GR)
p_amb = 101325    # Pa (GR)
r_air = 8.314     # J/mol/K
mol_air = 0.02897 # kg/mol

# kerosene
lhv = 43.2e6 # J/kg

# EIx # kg/kg
ei_co2 = 3.16
ei_h2o = 1.24
ei_so2 = 1.176e-3
ei_h2so4 = 3.6e-5

# Reference NOx for basic, using NO2 mass basis
reference_nox = 28.1e6 # kg
reference_gwp100_nox = 34.7 # NO2 basis