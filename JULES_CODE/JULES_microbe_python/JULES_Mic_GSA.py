import numpy as np
import pandas as pd
from SALib.analyze import rbd_fast
from pyDOE import *
from scipy.stats import uniform

from JULES_Microbe_func_single_mg import JULES_Microbe_mg

### ------------------------------------------------------------------ Read Soil T, CH4 emission --------------------------------------------------------------------------- ###
Lompo_soilT_CH4 = pd.read_csv('/Users/y.liu13/Documents/TropMethane/JULES_CODE/JULES_Microbe/Data/Lompo_met_CH4_GPP_2006-2010.csv',\
                              header = 0, index_col = None, usecols = [0, 17, 19, 34])

Lompo_soilT_CH4.columns.values[0] = 'TIMESTAMP_END'
Lompo_soilT_CH4.columns.values[1] = 'soilT_7cm'
Lompo_soilT_CH4.columns.values[2] = 'soilT_30cm'
Lompo_soilT_CH4.columns.values[3] = 'CH4_flux'

col = Lompo_soilT_CH4['TIMESTAMP_END'].astype(str)

# Add time only if missing
col = col.apply(lambda x: x if ':' in x else x + ' 00:00')

# Now parse
Lompo_soilT_CH4['TIMESTAMP_END'] = pd.to_datetime(col, format='%d.%m.%Y %H:%M')

Lompo_soilT_CH4 = Lompo_soilT_CH4.set_index('TIMESTAMP_END')

Lompo_soilT_CH4 = Lompo_soilT_CH4.asfreq('30T')

# Lompo_soilT_CH4['CH4_flux'] = Lompo_soilT_CH4['CH4_flux'].mask(Lompo_soilT_CH4['CH4_flux'] < 0)

# Lompo_soilT_CH4_3h_avg = Lompo_soilT_CH4.rolling(window = 6, min_periods = 2, center = True).mean() # Smooth noisy observations for both Soil T and CH4 emission (rolling window (3h) average)

Lompo_soilT_CH4_1D_avg = Lompo_soilT_CH4.resample('1D').mean()       # 'DatetimeIndexResampler' object, len: 1826

# NaN_count = Lompo_soilT_CH4_1D_avg.count()        # there are 454 days with ch4 measurements less than 5 data in a day

# Get the non-NaN positional index in column 'CH4_flux_mgCH4_m-2_s-1'
row_numbers_non_NaN = Lompo_soilT_CH4_1D_avg.index[~Lompo_soilT_CH4_1D_avg['CH4_flux'].isna()]

row_index_non_NaN = Lompo_soilT_CH4_1D_avg.index.get_indexer_for(row_numbers_non_NaN)

# Soil T observations
soilT = Lompo_soilT_CH4_1D_avg.iloc[:, :2].to_numpy()

### ------------------------------------------------------------ Create a climatoligical year ------------------------------------------------------------------- ###
# -------------- Create a Climatological Year (Average Soil T over 6 Years)
# Get 6 intergral year's data
Lompo_soilT_CH4_1D_avg_intyr = Lompo_soilT_CH4_1D_avg.iloc[:365 * 4 * 1, :]

# Split into chunks according to years (each chunk is a DataFrame of shape (17520*6))
Lompo_chunks = [Lompo_soilT_CH4_1D_avg_intyr.iloc[i * 365*1 : (i+1) * 365*1] for i in range(4)]

# Stack chunks (convert to numpy array first), and take average over time
Lompo_3d = np.stack([chunk.to_numpy() for chunk in Lompo_chunks], axis=0)       # shape (4(number of years), 365, 3)

Climato_Mean_Lompo_soilT_CH4 = np.mean(Lompo_3d, axis = 0)

# Climatological Year Soil T Drive
Climato_soilT = Climato_Mean_Lompo_soilT_CH4[:, :2]           # shape(17520, 5)                                                      

### ------------------------------------------------------------------ C Observations --------------------------------------------------------------------------- ###
# Soil Temperature Layers (2 Layers)
z = np.array([0.07, 0.3])
dzsoil = np.array([0.14, 0.32]) # in total: 0.42m

SL_tops = np.cumsum(dzsoil)
SL_bots = np.concatenate(([0], SL_tops[:-1]))

lys = len(z)

# Soil C observations
C_obs = np.array([24, 30, 51])           # Unit: kgC/m^3, Layers (0-0.1m, 0.1-0.3m, >0.3m)

C_in_SLs = np.array([24 * 0.1 + 30 * (0.14 - 0.1), 30 * (0.3 - 0.14) + 51 * (0.46 - 0.3)])

## =============================================================================================================== ##
##                                                 GSA Framework                                                   ##
## =============================================================================================================== ##
problem = {
    'num_vars': 10,

    'names': ['k1', 'Q1', 'k2', 'Q2', 'f', 'kd', 'alpha', 'rho', 'mu', 'tau'],

    'bounds': [[0.2, 0.9],
               [1.5, 5],
               [0.0002, 0.04],
               [2, 5],
               [0.02, 0.35],
               [5e-6, 0.0003],
               [0.002, 0.15],
               [1, 20],
               [5e-5, 0.005],
               [2.5, 8.5]]
}

params = lhs(10, samples = 100000, criterion = 'maximin')

bounds = np.array(problem['bounds'])

design = np.zeros_like(params)

for i in range(bounds.shape[0]):
    design[:, i] = uniform(loc = bounds[i, 0], scale = bounds[i, 1] - bounds[i, 0]).ppf(params[:, i])

Target = np.zeros([params.shape[0]])


T0 = 273.15
dt = 24
timesteps_spin = 1 * 365 * 1
nspin = 200

for i, m in enumerate(params):
    
    k1, Q1, k2, Q2, f, kd, alpha, rho, miu, tau = m

    S_spin_end = np.ones(5) * 20000
    B_spin_end = np.ones(5) * 14000
    m_act_spin_end = np.ones(5) * 0.5
    a_mean_spin_end = np.ones(5) * 1.3

    for sp in range(nspin):
        _, sp_S, sp_B, sp_m_act, sp_a_mean = JULES_Microbe_mg(timesteps_spin, dt, \
                      z, dzsoil, C_in_SLs, Climato_soilT, T0, \
                      S_spin_end, B_spin_end, m_act_spin_end, a_mean_spin_end, \
                      k1, Q1, k2, Q2, f, kd, alpha, rho, miu, tau)
        
        S_spin_end = sp_S[-1]
        B_spin_end = sp_B[-1]
        m_act_spin_end = sp_m_act[-1]
        a_mean_spin_end = sp_a_mean[-1]

    CH4_modelled = JULES_Microbe_mg(timesteps_spin, dt, \
                                 z, dzsoil, C_in_SLs, Climato_soilT, T0, \
                                    S_spin_end, B_spin_end, m_act_spin_end, a_mean_spin_end, \
                                        k1, Q1, k2, Q2, f, kd, alpha, rho, miu, tau)[0]
    
    Target[i] = np.sum(CH4_modelled * 24)       # Annual cumulative CH4 emission mgC/m^2/year

    if i % 100 == 0:
        print(i)

Si = rbd_fast.analyze(problem, design, Target)

Si_df = Si.to_df()

Si_df.to_csv('/Users/y.liu13/Documents/TropMethane/Results/Lompo/Lompo_GSA.csv')


