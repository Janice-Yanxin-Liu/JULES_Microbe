import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from SALib.analyze import rbd_fast
from pyDOE import *

from scipy.stats import uniform

from JULES_Microbe_WTD import JULES_Microbe_WTD_Model

Twt_CH4_soilT_WTD = pd.read_csv('/lustre/home/yl1233/Data/AMF_US-Twt.csv', \
    header = 2, index_col = None, usecols = ['TIMESTAMP_END', 'TS_PI_1', 'TS_PI_2', 'TS_PI_3', 'TS_PI_4', 'TS_PI_5', 'WTD', 'FCH4_PI_F'], \
        dtype = {'TIMESTAMP_END': int})

Twt_CH4_soilT_WTD['TIMESTAMP_END'] = Twt_CH4_soilT_WTD['TIMESTAMP_END'].astype(str)

Twt_CH4_soilT_WTD['TIMESTAMP_END'] = pd.to_datetime(Twt_CH4_soilT_WTD['TIMESTAMP_END'], format = '%Y%m%d%H%M')

Twt_CH4_soilT_WTD = Twt_CH4_soilT_WTD.set_index('TIMESTAMP_END')

Twt_CH4_soilT_WTD = Twt_CH4_soilT_WTD.asfreq('30T')

Twt_CH4_soilT_WTD = Twt_CH4_soilT_WTD.mask(Twt_CH4_soilT_WTD == -9999, np.nan)     # Replace -9999 with NaN

Twt_CH4_soilT_WTD = Twt_CH4_soilT_WTD.loc['2009-07-23 00:00:00' : '2017-04-04 09:00:00']

Twt_CH4_soilT_WTD['FCH4_PI_F'] = Twt_CH4_soilT_WTD['FCH4_PI_F'].mask(Twt_CH4_soilT_WTD['FCH4_PI_F'] < 0)

Twt_CH4_soilT_WTD_3h_rolling = Twt_CH4_soilT_WTD.rolling(window = 6, min_periods = 2, center = True).mean()

Twt_CH4_soilT_WTD_6H_avg = Twt_CH4_soilT_WTD_3h_rolling.resample('6H').mean()

# Only keep 7 interger years' data and delete 2012-02-29 & 2016-02-29
Twt_CH4_soilT_WTD_6H_avg = Twt_CH4_soilT_WTD_6H_avg['2009-07-23 00:00:00':'2016-07-22 23:30:00']
Twt_CH4_soilT_WTD_6H_avg = Twt_CH4_soilT_WTD_6H_avg[~ ((Twt_CH4_soilT_WTD_6H_avg.index.month == 2) & (Twt_CH4_soilT_WTD_6H_avg.index.day == 29))]       # (10220,7)

# ------------------------------------------------------- CH4 Flux (7 integer years) --------------------------------------------------------- #
Twt_CH4 = Twt_CH4_soilT_WTD_6H_avg['FCH4_PI_F'].to_numpy() * 4.32 * 1e-2                 # shape(122640,)

# Climato_CH4
Twt_CH4_chunks = [Twt_CH4[i * 365 * 4 : (i+1) * 365 * 4] for i in range(7)]
Twt_CH4_3d = np.stack([chunk for chunk in Twt_CH4_chunks], axis = 0)
Climato_CH4 = np.mean(Twt_CH4_3d, axis = 0)          # shape(1460,)

# ------------------------------------------- Fill WTD NaN (Linear interpolate) (7 integer years) --------------------------------------------- #
Twt_WTD_filled = Twt_CH4_soilT_WTD_6H_avg['WTD'].interpolate(method = 'linear').to_numpy()     # shape(122640,)
Twt_WTD_filled = - Twt_WTD_filled            # Below soil surface is positive value

Twt_WTD_chunks = [Twt_WTD_filled[i * 365 * 4 : (i+1) * 365 * 4] for i in range(7)]
Twt_WTD_3d = np.stack([chunk for chunk in Twt_WTD_chunks], axis = 0)

# Climato_WTD
Climato_WTD = np.mean(Twt_WTD_3d, axis = 0)          # shape(1460,)

# ------------------------------------------ Fill Soil T NaN (with Climatological Year values) ------------------------------------------- #
Twt_soilT_6H_avg = Twt_CH4_soilT_WTD_6H_avg[['TS_PI_1', 'TS_PI_2', 'TS_PI_3', 'TS_PI_4', 'TS_PI_5']].to_numpy()

Twt_soilT_chunks = [Twt_soilT_6H_avg[i * 365 * 4 : (i+1) * 365 * 4] for i in range(7)]

Twt_soilT_3d = np.stack([chunk for chunk in Twt_soilT_chunks], axis = 0)       # shape (7(number of years), 365 * 4, 7)

Climato_soilT = np.nanmean(Twt_soilT_3d, axis = 0)    # shape(1460, 5)

# Fill NaN in each year with Climatological Year (only for soilT)
dates_2009 = pd.date_range('2009-07-23 00:00:00', '2010-07-22 18:00:00', freq = '6H')
Twt_2009_soilT = pd.DataFrame(Twt_soilT_chunks[0], index = dates_2009, columns = ['TS_PI_1', 'TS_PI_2', 'TS_PI_3', 'TS_PI_4', 'TS_PI_5'])
Twt_2009_soilT_filled = Twt_2009_soilT.where(~Twt_2009_soilT.isna(), Climato_soilT)

dates_2010 = pd.date_range('2010-07-23 00:00:00', '2011-07-22 18:00:00', freq = '6H')
Twt_2010_soilT = pd.DataFrame(Twt_soilT_chunks[1], index = dates_2010, columns = ['TS_PI_1', 'TS_PI_2', 'TS_PI_3', 'TS_PI_4', 'TS_PI_5'])
Twt_2010_soilT_filled = Twt_2010_soilT.where(~Twt_2010_soilT.isna(), Climato_soilT)

dates_2011 = pd.date_range('2011-07-23 00:00:00', '2012-07-22 18:00:00', freq = '6H')
dates_2011 = dates_2011[~((dates_2011.month == 2) & (dates_2011.day == 29))]
Twt_2011_soilT= pd.DataFrame(Twt_soilT_chunks[2], index = dates_2011, columns = ['TS_PI_1', 'TS_PI_2', 'TS_PI_3', 'TS_PI_4', 'TS_PI_5'])
Twt_2011_soilT_filled = Twt_2011_soilT.where(~Twt_2011_soilT.isna(), Climato_soilT)

dates_2012 = pd.date_range('2012-07-23 00:00:00', '2013-07-22 18:00:00', freq = '6H')
Twt_2012_soilT = pd.DataFrame(Twt_soilT_chunks[3], index = dates_2012, columns = ['TS_PI_1', 'TS_PI_2', 'TS_PI_3', 'TS_PI_4', 'TS_PI_5'])
Twt_2012_soilT_filled = Twt_2012_soilT.where(~Twt_2012_soilT.isna(), Climato_soilT)

dates_2013 = pd.date_range('2013-07-23 00:00:00', '2014-07-22 18:00:00', freq = '6H')
Twt_2013_soilT = pd.DataFrame(Twt_soilT_chunks[4], index = dates_2013, columns = ['TS_PI_1', 'TS_PI_2', 'TS_PI_3', 'TS_PI_4', 'TS_PI_5'])
Twt_2013_soilT_filled = Twt_2013_soilT.where(~Twt_2013_soilT.isna(), Climato_soilT)

dates_2014 = pd.date_range('2014-07-23 00:00:00', '2015-07-22 18:00:00', freq = '6H')
Twt_2014_soilT = pd.DataFrame(Twt_soilT_chunks[5], index = dates_2014, columns = ['TS_PI_1', 'TS_PI_2', 'TS_PI_3', 'TS_PI_4', 'TS_PI_5'])
Twt_2014_soilT_filled = Twt_2014_soilT.where(~Twt_2014_soilT.isna(), Climato_soilT)

dates_2015 = pd.date_range('2015-07-23 00:00:00', '2016-07-22 18:00:00', freq = '6H')
dates_2015 = dates_2015[~((dates_2015.month == 2) & (dates_2015.day == 29))]
Twt_2015_soilT = pd.DataFrame(Twt_soilT_chunks[6], index = dates_2015, columns = ['TS_PI_1', 'TS_PI_2', 'TS_PI_3', 'TS_PI_4', 'TS_PI_5'])
Twt_2015_soilT_filled = Twt_2015_soilT.where(~Twt_2015_soilT.isna(), Climato_soilT)

Twt_soilT_filled = pd.concat([Twt_2009_soilT_filled, Twt_2010_soilT_filled, Twt_2011_soilT_filled, \
                    Twt_2012_soilT_filled, Twt_2013_soilT_filled, Twt_2014_soilT_filled, Twt_2015_soilT_filled], axis=0)      # shape(10220, 6)

# --------------------------------------------------- Soil T Layers ---------------------------------------------------- #
z = np.array([0.015, 0.045, 0.08, 0.16, 0.32])
dzsoil = np.array([0.03, 0.03, 0.04, 0.12, 0.2]) # in total: 0.42m

SL_tops = np.cumsum(dzsoil)
SL_bots = np.concatenate(([0], SL_tops[:-1]))

# --------------------------------------------------- Soil C ---------------------------------------------------- #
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

C_in_SLs = np.array([interp_C(SL_bot, SL_top) for SL_bot, SL_top in zip(SL_bots, SL_tops)])       # C_in_SLs Unit: kg C/m^2, shape(5,)  

C_in_SLs = C_in_SLs * 1e6         

## =============================================================================================================== ##
##                                                 GSA Framework                                                   ##
## =============================================================================================================== ##
problem = {
    'num_vars': 16,

    'names': ['k1', 'Q1_anaerob', 'Q1_aerob', 'k2', 'Q2', 'f', 'kd', 'alpha', 'rho', 'mu', 'tau', 'tau_oxid', 'tau_d', 'tau_r', 'D_opt', 'D_thresh'],

    'bounds': [[3e-5, 0.001],
               [1.5, 5],
               [2, 3],
               [6e-5, 0.2],
               [2, 5],
               [0.02, 0.35],
               [1e-5, 0.002],
               [0.003, 0.17],
               [0.2, 60],
               [6e-5, 0.01],
               [2.5, 8.5],
               [4, 10],
               [11, 22],
               [3, 8],
               [0.2, 0.5],
               [0.02, 0.2]]
}

params = lhs(16, samples = 1000, criterion = 'maximin')

bounds = np.array(problem['bounds'])

design = np.zeros_like(params)

for i in range(bounds.shape[0]):
    design[:, i] = uniform(loc = bounds[i, 0], scale = bounds[i, 1] - bounds[i, 0]).ppf(params[:, i])

Target = np.zeros([params.shape[0]])

T0 = 273.15
dt = 6
timesteps_spin = 1 * 365 * 4
nspin = 100

for i, m in enumerate(params):
    
    k1, Q1_anaerob, Q1_aerob, k2, Q2, f, kd, alpha, rho, mu, tau, tau_oxid, tau_d, tau_r, D_opt, D_thresh = m

    S_spin_end = np.ones(5) * 40000
    B_spin_end = np.ones(5) * 27500    
    m_act_spin_end = np.ones(5) * 0.5
    a_mean_spin_end = np.ones(5) * 2.8
    D_spin_end = np.ones(5) * 0.01

    for sp in range(nspin):
        _, sp_S, sp_B, sp_m_act, sp_a_mean, sp_D = JULES_Microbe_WTD_Model(timesteps_spin, dt, \
                      z, dzsoil, C_in_SLs, Climato_soilT, Climato_WTD, T0, \
                      S_spin_end, B_spin_end, m_act_spin_end, a_mean_spin_end, D_spin_end, \
                      k1, Q1_anaerob, Q1_aerob, k2, Q2, f, kd, alpha, rho, mu, tau, tau_oxid, \
                      tau_r, tau_d, D_opt, D_thresh)
        
        S_spin_end = sp_S[-1]
        B_spin_end = sp_B[-1]
        m_act_spin_end = sp_m_act[-1]
        a_mean_spin_end = sp_a_mean[-1]
        D_spin_end = sp_D[-1]

    CH4_modelled = JULES_Microbe_WTD_Model(timesteps_spin, dt, \
                      z, dzsoil, C_in_SLs, Climato_soilT, Climato_WTD, T0, \
                      S_spin_end, B_spin_end, m_act_spin_end, a_mean_spin_end, D_spin_end, \
                      k1, Q1_anaerob, Q1_aerob, k2, Q2, f, kd, alpha, rho, mu, tau, tau_oxid, \
                      tau_r, tau_d, D_opt, D_thresh)[0]                     # a list
    
    Target[i] = np.sum(np.array(CH4_modelled) * 6)       # Annual cumulative CH4 emission mgC/m^2 in a year

    if i % 100 == 0:
        print(i)

Si = rbd_fast.analyze(problem, design, Target)

Si_df = Si.to_df()

# Si_df.to_csv('/Users/y.liu13/Documents/TropMethane/Results/Lompo/Lompo_GSA.csv')

Si_df.to_csv('/lustre/home/yl1233/GSA_Cali/Results/Twitchell_WTD_GSA.csv')
