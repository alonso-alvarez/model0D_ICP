import numpy as np
import os
import sys
import seaborn as sns
import pandas as pd
import matplotlib.pyplot as plt
from equations_icp_csk_ctrl_strl import system, system_ctrl
from equations_icp_csk_ctrl_strl import set_initial_condition_mean, set_boundary_data

inputHR = float(sys.argv[1])
inputID = int( sys.argv[2] )
print( inputHR, inputID )

#
# load parameters
#
param_file_vasculature = 'params/params_vasculature.txt'
param_file_brain = 'params/params_brain.txt'
param_file_others = 'params/params_others.txt'
param_file_ctrl = 'params/params_ctrl.txt'
cfg_file = 'params/protocol.cfg'
df_params_vasculature = pd.read_csv(param_file_vasculature,sep='\t',header=0,index_col=0)
df_params_brain = pd.read_csv(param_file_brain,sep='\t',header=0,index_col=0)
df_params_others = pd.read_csv(param_file_others,sep='\t',header=0,index_col=0)
df_params_ctrl = pd.read_csv(param_file_ctrl,sep='\t',header=0,index_col=0)
df_protocol = pd.read_csv(cfg_file,sep='\t',header=0,index_col=0)
#
ndim   = 49
ndim_c = 12
#
plot_boundary_data = False
#
# set boundary data
#
arterial_segment_indexes_left = [131,162,211]
arterial_segment_indexes_right = [128,161,207]
arterial_pressure_files_left = ['../summary/sample%.6d_mid'%(inputID)+str(index)+'.txt' for index in arterial_segment_indexes_left]
arterial_pressure_files_right = ['../summary/sample%.6d_mid'%(inputID)+str(index)+'.txt' for index in arterial_segment_indexes_right]
#arterial_pressure_files_left = ['input/adan_mid_'+str(index)+'.txt' for index in arterial_segment_indexes_left]
#arterial_pressure_files_right = ['input/adan_mid_'+str(index)+'.txt' for index in arterial_segment_indexes_right]
#
mean_boundary_data_left = set_boundary_data(arterial_pressure_files_left,plot_boundary_data)
mean_boundary_data_right = set_boundary_data(arterial_pressure_files_right,plot_boundary_data)
#
# set protocol parameters
#
HR = inputHR #float(df_protocol.at['HR','value'])
Ncyc = int(df_protocol.at['Ncyc','value'])
Ncyclastwrite = int(df_protocol.at['Ncyclastwrite','value'])
Ndtcyc = int(df_protocol.at['Ndtcyc','value'])
Ncycplot = int(df_protocol.at['Ncycplot','value'])
Nout = int(df_protocol.at['Nout','value'])
tol = float(df_protocol.at['tol','value'])
model = int(df_protocol.at['model','value'])
control_cycle_begins = df_protocol.at['control','value']
#
if model == 1:
    nonlinear = True
else:
    nonlinear = False
#
if control_cycle_begins > 0:
    control = 0
    tag_ctrl = 'ctrla'
    print('with control starting at cycle', control_cycle_begins)
elif control_cycle_begins < 0:
    control = 1
    tag_ctrl = 'ctrl'
    print('with control with reference values from initial condition file')
else:
    control = 0
    tag_ctrl = 'nctrl'
    print('without control')
#
tag_param = 'Ebr_dn'
tag_param_ini = 'p0_ref'
#
tag_inf = 'inf%02d' % (df_params_ctrl.at['Vinf','value'], )
#
testlabel = 'inc_'+tag_ctrl+'_'+tag_inf+'_strl_'+tag_param
#
Tcardiac = 60./HR
dt = Tcardiac/Ndtcyc
dt_c = Tcardiac
#
Ndt = Ndtcyc*Ncyc # total number of time steps in the simulation
#
if Ncyclastwrite >= 0:
    Ndtwrite = Ndtcyc*Ncyclastwrite
#
    Ndtstart_write = Ndt - Ndtwrite
else:
    Ndtstart_write = 0
#
# read initial condition
#
restart = 1
if control_cycle_begins < 0:
    restartfile = 'input/sim_inicond_'+tag_param_ini+'.txt'
    restartfile_mean = 'input/sim_inicond_'+tag_param_ini+'_mean.txt'
else:
    restartfile = 'input/sim_inicond.txt'
    restartfile_mean = 'input/sim_inicond_mean.txt'
#
# get initial condition
#
t0, xn0, xn0_mean = set_initial_condition_mean(restart,restartfile,restartfile_mean,ndim,ndim_c)
xini_mean  = xn0_mean.copy()
xini_condition = False
xn0_c = xini_mean.copy()
#
# create results file
#
resfolder     = 'results'
nameresfile   = resfolder+'/icp_results_'+testlabel+'.txt'
nameresfilem  = resfolder+'/icp_results_'+testlabel+'_mean.txt'
namelogfile   = resfolder+'/log_'+testlabel+'.txt'
#
if not os.path.exists(resfolder):
   os.makedirs(resfolder)
#
time = np.array([t0])
result0 = np.concatenate((time, xn0))
resultm0 = np.concatenate((time, xn0_c))
#
if Ncyclastwrite < 0:
    resfile = open(nameresfile,'w')
    np.savetxt(resfile, result0, fmt='%1.9e', newline=" ")
    resfile.write("\n")
    resfile.close()
else:
    with open(nameresfile, "w") as file:
        pass
resfilem = open(nameresfilem,'w')
np.savetxt(resfilem, resultm0, fmt='%1.9e', newline=" ")
resfilem.write("\n")
resfilem.close()
#
# initiate temporal loop
#
xn1k1m = 0.*np.copy(xn0)
#
for i in range(Ndt):
    tn = t0 + (i+1)*dt
#
    xn1k0 = np.copy(xn0)
    iconv = 0
    m = 0
#
# activate control mechanism if condition applies
#
    if (i // Ndtcyc > control_cycle_begins) & (not xini_condition):
        #print('entrei')
        #control = 1
        control = 0
        xini_mean = xn0_c.copy()
        xini_condition = True

        # update input
        #arterial_pressure_files_left = ['input_raw/SV1p4_adan_mid_'+str(index)+'.txt' for index in arterial_segment_indexes_left]
        #arterial_pressure_files_right = ['input_raw/SV1p4_adan_mid_'+str(index)+'.txt' for index in arterial_segment_indexes_right]
#
        #mean_boundary_data_left = set_boundary_data(arterial_pressure_files_left,plot_boundary_data)
        #mean_boundary_data_right = set_boundary_data(arterial_pressure_files_right,plot_boundary_data)
#
    while (iconv == 0 and m < 30):
        m = m+1
#
# assemble system of equations here (matrix A, vector b)
#
        A, b = system(df_params_vasculature,df_params_brain,df_params_others,df_params_ctrl,
                      mean_boundary_data_left,mean_boundary_data_right,
                      xn1k0,xn0,tn,ndim,Tcardiac,dt,nonlinear,xn0_c,control)
        xn1k1 = np.linalg.solve(A,b)
#
# check negative volumes
#
        if model > 0: # nonlinear model
            rlx = 1.0
            xn1k1 = (1.0-rlx)*xn1k0 + rlx*xn1k1
            ddif = xn1k1-xn1k0
            errmax = np.max(np.absolute(ddif))
            index_max = max(range(len(ddif)), key=ddif.__getitem__)
#
            if errmax < tol:
                iconv = 1
            else:
                xn1k0 = np.copy(xn1k1)
        else:
            iconv = 1
#
# COMPUTE MEAN VALUES AT END OF CYCLE TO DRIVE AUTOREGULATION
#
    xn1k1m = xn1k1m + xn1k1
    nn, mm = divmod(i+1,Ndtcyc)
#
    if(mm==0):
        xn1k1m = xn1k1m/Ndtcyc
        xn0_c[:ndim] = xn1k1m.copy()
        xn1_c = system_ctrl(df_params_vasculature,df_params_ctrl,xn0_c,xini_mean,dt_c,ndim,control)
        xn0_c = np.copy(xn1_c)
#
        time = np.array([tn])
        resultm1 = np.concatenate((time, xn1_c))
#
        if i >= 0:#Ndtstart_write:
            resfilem = open(nameresfilem,'a')
            np.savetxt(resfilem, resultm1, fmt='%1.9e', newline=" ")
            resfilem.write("\n")
            resfilem.close()
#
        xn1k1m = 0.*xn1k1m
#
    else:
        xn1_c = np.copy(xn0_c)
#
    nn, mm = divmod(i+1,Nout)
    if(mm==0):
        if model > 0:
            print("Time: %1.6f - Converged in %i its with max err %1.6e in DoF %i" % (tn, m, errmax, index_max))
        else:
            print("Time: %1.6f" % (tn))
    xn1 = np.copy(xn1k1)
    xn0 = np.copy(xn1)
#
# write converged solution to output file
#
    time = np.array([tn])
    result1 = np.concatenate((time, xn1))
    if i >= Ndtstart_write:
        resfile = open(nameresfile,'a')
        np.savetxt(resfile, result1, fmt='%1.9e', newline=" ")
        resfile.write("\n")
        resfile.close()

str0 = 'cp ./results/icp_results_inc_ctrla_inf00_strl_Ebr_dn.txt ./summary/icp_sample%.6d.txt'%(inputID)
os.system(str0)
str0 = 'cp ./results/icp_results_inc_ctrla_inf00_strl_Ebr_dn_mean.txt ./summary/icp_sample%.6d_mean.txt'%(inputID)
os.system(str0)
