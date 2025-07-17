import numpy as np
import pandas as pd
from SALib.analyze import rbd_fast
from pyDOE import *
from scipy.stats import uniform

from JULES_Microbe_func_single_mg import JULES_Microbe_mg

### ------------------------------------------------------------------ Read Soil T, CH4 emission --------------------------------------------------------------------------- ###
# Twitchell_CH4_soilT = pd.read_csv('/Users/janiceliu/Documents/TropMethane/JULES_CODE/JULES_microbe_python/Data/AMF_US-Tw1.csv', \
#     header = 2, index_col = None, usecols = ['TIMESTAMP_END', 'TS_PI_1', 'TS_PI_2', 'TS_PI_3', 'TS_PI_4', 'TS_PI_5', 'FCH4_PI_F'], \
#         dtype = {'TIMESTAMP_END': int})

Twitchell_CH4_soilT = pd.read_csv('/home/users/yl1233/Bayesian_Cali/Input_data/AMF_US-Tw1.csv', \
    header = 2, index_col = None, usecols = ['TIMESTAMP_END', 'TS_PI_1', 'TS_PI_2', 'TS_PI_3', 'TS_PI_4', 'TS_PI_5', 'FCH4_PI_F'], \
        dtype = {'TIMESTAMP_END': int})

Twitchell_CH4_soilT['TIMESTAMP_END'] = Twitchell_CH4_soilT['TIMESTAMP_END'].astype(str)

Twitchell_CH4_soilT['TIMESTAMP_END'] = pd.to_datetime(Twitchell_CH4_soilT['TIMESTAMP_END'], format = '%Y%m%d%H%M')

Twitchell_CH4_soilT = Twitchell_CH4_soilT[26832:]

Twitchell_CH4_soilT = Twitchell_CH4_soilT.set_index('TIMESTAMP_END')

Twitchell_CH4_soilT = Twitchell_CH4_soilT.asfreq('30T')

Twitchell_CH4_soilT = Twitchell_CH4_soilT.mask(Twitchell_CH4_soilT < 0, np.nan) # Replace negative T observations with NaN

Twitchell_CH4_soilT_3h_avg = Twitchell_CH4_soilT.rolling(window = 6, min_periods = 2, center = True).mean() # Smooth noisy observations for both Soil T and CH4 emission (rolling window (3h) average)

Twitchell_CH4_soilT_2d_avg = Twitchell_CH4_soilT.rolling(window = 96, center = True).mean() # 2d rolling window average data as a trendline

Twitchell_CH4_soilT_2d_avg = Twitchell_CH4_soilT_2d_avg.interpolate(method = 'polynomial', order = 3) # Fill NaN in '2d rolling window average' with Polynomial, to get a smooth trendline

Twitchell_CH4_soilT_3h_avg_filled = Twitchell_CH4_soilT_3h_avg.fillna(Twitchell_CH4_soilT_2d_avg) # Fill NaN in '3h rolling window average' with '2d rolling window average' smooth trendline

Twitchell_CH4_soilT_1D_avg = Twitchell_CH4_soilT_3h_avg_filled.resample('1D').mean()

soilT = Twitchell_CH4_soilT_1D_avg.iloc[:, :5].to_numpy() 

### ------------------------------------------------------------ Create a climatoligical year ------------------------------------------------------------------- ###
# Get 6 intergral year's data
Twitchell_CH4_soilT_1D_avg_intyr = Twitchell_CH4_soilT_1D_avg.iloc[:365*6*1, :]

# Split into chunks according to years (each chunk is a DataFrame of shape (17520*6))
Twitchell_chunks = [Twitchell_CH4_soilT_1D_avg_intyr.iloc[i * 365*1 : (i+1) * 365*1] for i in range(6)]

# Stack chunks (convert to numpy array first), and take average over time
Twitchell_3d = np.stack([chunk.to_numpy() for chunk in Twitchell_chunks], axis=0)       # shape (6(number of years), 17520, 6)

Climato_Mean_Twitchell_CH4_soilT = np.mean(Twitchell_3d, axis = 0)

# Climatological Year Soil T Drive
Climato_soilT = Climato_Mean_Twitchell_CH4_soilT[:, :5]                                           # shape(17520, 5)                                                      
 
### ------------------------------------------------------------------ C Observations --------------------------------------------------------------------------- ###
# Soil Layers
z = np.array([0.015, 0.045, 0.08, 0.16, 0.32])
dzsoil = np.array([0.03, 0.03, 0.04, 0.12, 0.2]) # in total: 0.42m

SL_tops = np.cumsum(dzsoil)
SL_bots = np.concatenate(([0], SL_tops[:-1]))

lys = len(z)

# Soil C observations
C_z = np.array([0.075, 0.2, 0.4])
C_obs = np.array([30.5, 66.4, 81.2])                                                                # C_obs Unit: kg C/m^3

CL_tops = np.array([C_z[i] + 0.5 * (C_z[i+1] - C_z[i]) for i in range(len(C_z) - 1)])

CL_tops = np.concatenate((CL_tops, np.array([C_z[-1] + (C_z[-1] - CL_tops[-1])])))
CL_bots = np.concatenate(([0], CL_tops[:-1]))

C_in_L = C_obs * (CL_tops - CL_bots)                                                                # C_in_L Unit: kg C/m^2

def interp_C(SL_bot, SL_top):       # Interpolate Soil C onto same level as Soil T

    C_in_SL = 0

    for i in range(len(C_in_L)):
        if CL_bots[i] <= SL_top and CL_tops[i] >= SL_bot:
            C_in_SL += C_in_L[i]
            if CL_bots[i] < SL_bot:
                C_in_SL -= (SL_bot - CL_bots[i])/(CL_tops[i] - CL_bots[i]) * C_in_L[i]
            if CL_tops[i] > SL_top:
                C_in_SL -= (CL_tops[i] - SL_top)/(CL_tops[i] - CL_bots[i]) * C_in_L[i]

    return C_in_SL

C_in_SLs = np.array([interp_C(SL_bot, SL_top) for SL_bot, SL_top in zip(SL_bots, SL_tops)])

C_in_SLs = C_in_SLs * 1e6 

## =============================================================================================================== ##
##                                                 GSA Framework                                                   ##
## =============================================================================================================== ##
problem = {
    'num_vars': 10,

    'names': ['k1', 'Q1', 'k2', 'Q2', 'f', 'kd', 'alpha', 'rho', 'mu', 'tau'],

    'bounds': [[3e-5, 0.001],
               [1.5, 5],
               [6e-5, 0.2],
               [2, 5],
               [0.02, 0.35],
               [1e-5, 0.002],
               [0.003, 0.17],
               [0.2, 60],
               [6e-5, 0.01],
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

    S_spin_end = np.ones(5) * 40000
    B_spin_end = np.ones(5) * 27500    
    m_act_spin_end = np.ones(5) * 0.5
    a_mean_spin_end = np.ones(5) * 2.3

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

# Si_df.to_csv('/Users/y.liu13/Documents/TropMethane/Results/Lompo/Lompo_GSA.csv')

Si_df.to_csv('/home/users/yl1233/Bayesian_Cali/Results/Twitchell_GSA.csv')

