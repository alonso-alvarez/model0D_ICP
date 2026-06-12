import math
import numpy as np
import matplotlib.pyplot as plt

def system(df_params_vasculature,df_params_brain,df_params_others,df_params_ctrl,
           boundary_data_left,boundary_data_right,
           xn1k0,xn0,tn,ndim,Tcardiac,dt,nonlinear,xn0_c,control):
#
# read parameters
#
# compartmental data
#
    Llv = df_params_brain.at['LV','length']
    A0lv = df_params_brain.at['LV','area0']
    Vven0l = Llv*A0lv
    Evenl = df_params_brain.at['LV','elastance']
#
    Lrv = df_params_brain.at['RV','length']
    A0rv = df_params_brain.at['RV','area0']
    Vven0r = Lrv*A0rv
    Evenr = df_params_brain.at['RV','elastance']
#
    L3v = df_params_brain.at['3V','length']
    A03v = df_params_brain.at['3V','area0']
    V3v0 = L3v*A03v
    E3v = df_params_brain.at['3V','elastance']
    R3v = df_params_brain.at['3V','resistance']
#
    Laos = df_params_brain.at['aos','length']
    A0aos = df_params_brain.at['aos','area0']
    Vaos0 = Laos*A0aos
    Eaos = df_params_brain.at['aos','elastance']
    Raos = df_params_brain.at['aos','resistance']
#
    L4v = df_params_brain.at['4V','length']
    A04v = df_params_brain.at['4V','area0']
    V4v0 = L4v*A04v
    E4v = df_params_brain.at['4V','elastance']
    R4v = df_params_brain.at['4V','resistance']
#
    Lcsas = df_params_brain.at['CSAS','length']
    A0csas = df_params_brain.at['CSAS','area0']
    Vcsas0 = Lcsas*A0csas
    Ecsas = df_params_brain.at['CSAS','elastance']
    Rcsas = df_params_brain.at['CSAS','resistance']
#
    Lssas = df_params_brain.at['SSAS','length']
    A0ssas = df_params_brain.at['SSAS','area0']
    Vssas0 = Lssas*A0ssas
    Essas = df_params_brain.at['SSAS','elastance']
    Rssas = df_params_brain.at['SSAS','resistance']
#
    Lbrpf = df_params_brain.at['BrPf','length']
    A0brpf = df_params_brain.at['BrPf','area0']
    Vbrp0f = Lbrpf*A0brpf
    Lbrps = df_params_brain.at['BrPs','length']
    A0brps = df_params_brain.at['BrPs','area0']
    Vbrp0s = Lbrps*A0brps
#
    Rartl_n = df_params_vasculature.at['Rart','left']
    Cartl = df_params_vasculature.at['Cart','left']
    Vart0l_n = df_params_vasculature.at['Vart0','left']
    Rcapl_n = df_params_vasculature.at['Rcap','left']
    Ccapl = df_params_vasculature.at['Ccap','left']
    Vcap0l_n = df_params_vasculature.at['Vcap0','left']
    Rvnll_n = df_params_vasculature.at['Rvnl','left']
    Cvnll = df_params_vasculature.at['Cvnl','left']
    Vvnl0l_n = df_params_vasculature.at['Vvnl0','left']
    Rvnl = df_params_vasculature.at['Rvn','left']
    Rstrll = df_params_vasculature.at['Rstrl','left']
#
    Rartr_n = df_params_vasculature.at['Rart','right']
    Cartr = df_params_vasculature.at['Cart','right']
    Vart0r_n = df_params_vasculature.at['Vart0','right']
    Rcapr_n = df_params_vasculature.at['Rcap','right']
    Ccapr = df_params_vasculature.at['Ccap','right']
    Vcap0r_n = df_params_vasculature.at['Vcap0','right']
    Rvnlr_n = df_params_vasculature.at['Rvnl','right']
    Cvnlr = df_params_vasculature.at['Cvnl','right']
    Vvnl0r_n = df_params_vasculature.at['Vvnl0','right']
    Rvnr = df_params_vasculature.at['Rvn','right']
    Rstrlr = df_params_vasculature.at['Rstrl','right']
#
    Rbr1l = df_params_vasculature.at['Rbr1','left']
    Rbr2l = df_params_vasculature.at['Rbr2','left']
    Rbr1r = df_params_vasculature.at['Rbr1','right']
    Rbr2r = df_params_vasculature.at['Rbr2','right']
#
    Qart_ven_const = df_params_others.at['Qart_ven_const','value']
    Qcap_br_const = df_params_others.at['Qcap_br_const','value']
    Qbr_ven_const = df_params_others.at['Qbr_ven_const','value']
#
    Psss = df_params_others.at['Psss','value']
#
    mu = df_params_others.at['viscosity','value']
    rho = df_params_others.at['density','value']
    Kspsss = df_params_others.at['Kspsss','value']
    Cskull = df_params_others.at['Cskull','value']
#
# INFUSION PARAMETERS
#
    Vinf = df_params_ctrl.at['Vinf','value']
    DTinf = df_params_ctrl.at['DTinf','value']
    Tini_inf = df_params_ctrl.at['Tini_inf','value']

#
# total cranial volume cavity
#
    Vcentral0 = V3v0+Vaos0+V4v0+Vcsas0
    Vbrp0 = Vbrp0f+Vbrp0s
#
    Vtot0l = Vart0l_n+Vcap0l_n+Vvnl0l_n+Vven0l + 0.5*Vcentral0 + 0.5*Vbrp0
    Vtot0r = Vart0r_n+Vcap0r_n+Vvnl0r_n+Vven0r + 0.5*Vcentral0 + 0.5*Vbrp0
#
# pressures - boundary data 
#
    Ndtcyc = Tcardiac/dt
    N, t = divmod(tn,Tcardiac)
    idxl = round(t/dt*(boundary_data_left.shape[0]-1)/Ndtcyc)
    idxr = round(t/dt*(boundary_data_right.shape[0]-1)/Ndtcyc)
#
    #PAl = boundary_data_left[idxl,2]
    #PAr = boundary_data_right[idxr,2]
    PAl = boundary_data( boundary_data_left,t);
    PAr = boundary_data( boundary_data_right,t);
#
    A = np.zeros((ndim,ndim))
    b = np.zeros(ndim)
#
#   set equation indexes
#
    iPartl  = 0 #
    iQartl  = 1 #
    iVartl  = 2 #
    iPcapl  = 3 #
    iQcapl  = 4 #
    iVcapl  = 5 #
    iPvnll  = 6 #
    iQvnll  = 7 #
    iVvnll  = 8 #
    iQvnl   = 9 #
    iPbrl   = 10
    iQbr1l  = 11 #
    iVbrl   = 12 #
    iPvenl  = 13 #
    iQbr2l  = 14 #
    iVvenl  = 15 #
    iQ3vl   = 16 #
    iPartr  = 17 #
    iQartr  = 18 #
    iVartr  = 19 #
    iPcapr  = 20 #
    iQcapr  = 21 #
    iVcapr  = 22 #
    iPvnlr  = 23 #
    iQvnlr  = 24 #
    iVvnlr  = 25 #
    iQvnr   = 26 #
    iPbrr   = 27
    iQbr1r  = 28 #
    iVbrr   = 29 #
    iPvenr  = 30 #
    iQbr2r  = 31 #
    iVvenr  = 32 #
    iQ3vr   = 33 #
    iP3v    = 34 #
    iV3v    = 35 #
    iPaos   = 36 #
    iQaos   = 37 #
    iVaos   = 38 #
    iP4v    = 39 #
    iQ4v    = 40 #
    iV4v    = 41 #
    iPcsas  = 42 #
    iQcsas  = 43 #
    iVcsas  = 44 #
    iPssas  = 45 #
    iQssas  = 46 #
    iVssas  = 47 #
    iQspsss = 48 #
#
# VASCULAR CHANGES DUE TO CONTROL
#
    iVartl_c = 0 + ndim
    iVcapl_c = 1 + ndim
    iVvnll_c = 2 + ndim
    iVartr_c = 3 + ndim
    iVcapr_c = 4 + ndim
    iVvnlr_c = 5 + ndim
#
    iCartl_c = 6 + ndim
    iCcapl_c = 7 + ndim
    iCvnll_c = 8 + ndim
    iCartr_c = 9 + ndim
    iCcapr_c = 10 + ndim
    iCvnlr_c = 11 + ndim
#
    fVartl_c = 1.
    fVcapl_c = 1.
    fVvnll_c = 1.
    fVartr_c = 1.
    fVcapr_c = 1.
    fVvnlr_c = 1.
#    
    if control == 1:
        fVartl_c = xn0_c[iVartl_c]
        fVcapl_c = xn0_c[iVcapl_c]
        fVvnll_c = xn0_c[iVvnll_c]
#
        fVartr_c = xn0_c[iVartr_c]
        fVcapr_c = xn0_c[iVcapr_c]
        fVvnlr_c = xn0_c[iVvnlr_c]
#
        Cartl = xn0_c[iCartl_c]
        Ccapl = xn0_c[iCcapl_c]
        Cvnll = xn0_c[iCvnll_c]
        Cartr = xn0_c[iCartr_c]
        Ccapr = xn0_c[iCcapr_c]
        Cvnlr = xn0_c[iCvnlr_c]
#
    Rartl = Rartl_n*(fVartl_c)**2.
    Rcapl = Rcapl_n*(fVcapl_c)**2.
    Rvnll = Rvnll_n*(fVvnll_c)**2.
#
    Rartr = Rartr_n*(fVartr_c)**2.
    Rcapr = Rcapr_n*(fVcapr_c)**2.
    Rvnlr = Rvnlr_n*(fVvnlr_c)**2.
#
########################################################
# MOMENTUM EQUATIONS
########################################################
#
# left/right arterioles compartments
    A[iQartl,iQartl] = Rartl
    A[iQartl,iPartl] = 1.
    b[iQartl] = PAl
#
    A[iQartr,iQartr] = Rartr
    A[iQartr,iPartr] = 1.
    b[iQartr] = PAr
#
# left/right capillaries compartments
    A[iQcapl,iQcapl] = Rcapl
    A[iQcapl,iPcapl] = 1.
    A[iQcapl,iPartl] = -1.
#
    A[iQcapr,iQcapr] = Rcapr
    A[iQcapr,iPcapr] = 1.
    A[iQcapr,iPartr] = -1.
#
# left/right venules compartments
    A[iQvnll,iQvnll] = Rvnll
    A[iQvnll,iPcapl] = -1.
    A[iQvnll,iPvnll] = 1.
#
    A[iQvnlr,iQvnlr] = Rvnlr
    A[iQvnlr,iPcapr] = -1.
    A[iQvnlr,iPvnlr] = 1.
#
# left/right veins compartments + starling resistor
#
    A[iQvnl,iQvnl] = Rvnl
    A[iQvnl,iPvnll] = -1.
#
#    Pdownl = Psss + xn1k0[iQvnl]*0.5*Rvnl # Pvnll estimated
#    if xn1k0[iPbrl] > Pdownl:
    A[iQvnl,iPbrl] = 1.
#    else:
#        b[iQvnl] = -Psss
#
    A[iQvnr,iQvnr] = Rvnr 
    A[iQvnr,iPvnlr] = -1.
#
#    Pdownr = Psss + xn1k0[iQvnr]*0.5*Rvnr # Pvnr estimated
#    if xn1k0[iPbrr] > Pdownr:
    A[iQvnr,iPbrr] = 1.
#    else:
#        A[iQvnr,iQvnr] = Rvnr
#        b[iQvnr] = -Psss
#
# left/right inlet brain parenchyma compartments
    A[iQbr1l,iQbr1l] = Rbr1l
#    if xn1k0[iPcapl] - xn1k0[iPbrl] > 0.: # implicit treatment of this nonlinearity
    A[iQbr1l,iPcapl] = -1.
    A[iQbr1l,iPbrl] = 1.
#
    A[iQbr1r,iQbr1r] = Rbr1r
#    if xn1k0[iPcapr] - xn1k0[iPbrr] > 0.: # implicit treatment of this nonlinearity
    A[iQbr1r,iPcapr] = -1.
    A[iQbr1r,iPbrr] = 1.
#
# left/right outlet brain parenchyma compartments
    A[iQbr2l,iQbr2l] = Rbr2l
    A[iQbr2l,iPbrl] = -1.
    A[iQbr2l,iPvenl] = 1.
#
    A[iQbr2r,iQbr2r] = Rbr2r
    A[iQbr2r,iPbrr] = -1.
    A[iQbr2r,iPvenr] = 1.
#
# left/right third ventricle compartment
    A[iQ3vl,iQ3vl] = R3v
    A[iQ3vl,iPvenl] = -1.
    A[iQ3vl,iP3v] = 1.
#
    A[iQ3vr,iQ3vr] = R3v
    A[iQ3vr,iPvenr] = -1.
    A[iQ3vr,iP3v] = 1.
#
# aqueduct of Sylvius compartment
    A[iQaos,iQaos] = Raos
    A[iQaos,iP3v] = -1.
    A[iQaos,iPaos] = 1.
#
# fourth ventricle compartment
    A[iQ4v,iQ4v] = R4v
    A[iQ4v,iPaos] = -1.
    A[iQ4v,iP4v] = 1.
#
# cranial subarachnoid space compartment
    A[iQcsas,iQcsas] = Rcsas
    A[iQcsas,iP4v] = -1.
    A[iQcsas,iPcsas] = 1.
#
# spinal subarachnoid space compartment
    A[iQssas,iQssas] = Rssas
    A[iQssas,iPcsas] = -1.
    A[iQssas,iPssas] = 1.
#
# resorption superior sagittal sinus
#    Kspsss0 = Kspsss
#    Kspsss = (Kspsss0 - 2e-6)*tn / 100000 / Tcardiac + 2e-6
    A[iQspsss,iQspsss] = 1./Kspsss
#    if xn0[iPcsas] - Psss > 0.: # explicit treatment of this nonlinearity
    if xn1k0[iPcsas] - Psss > 0.: # implicit treatment of this nonlinearity
        A[iQspsss,iPcsas] = -1.
        b[iQspsss] = -Psss
#
########################################################
# CHAMBER COMPLIANCE EQUATIONS
########################################################
#
# left/right arterioles compartments
    A[iPartl,iPartl] = 1.
    A[iPartl,iPbrl] = -1.
    A[iPartl,iVartl] = -1./Cartl
    b[iPartl] = -Vart0l_n/Cartl
#
    A[iPartr,iPartr] = 1.
    A[iPartr,iPbrr] = -1.
    A[iPartr,iVartr] = -1./Cartr
    b[iPartr] = -Vart0r_n/Cartr
#
# left/right capillaries compartments
    A[iPcapl,iPcapl] = 1.
    A[iPcapl,iPbrl] = -1.
    A[iPcapl,iVcapl] = -1./Ccapl
    b[iPcapl] = -Vcap0l_n/Ccapl
#
    A[iPcapr,iPcapr] = 1.
    A[iPcapr,iPbrr] = -1.
    A[iPcapr,iVcapr] = -1./Ccapr
    b[iPcapr] = -Vcap0r_n/Ccapr
#
# left/right venules compartments
#
#
#    Vestkl_condition = xn1k0[iPvnll] - xn1k0[iPbrl] + Vvnl0l_n/Cvnll
#    if Vestkl_condition > 0.:
    A[iPvnll,iPvnll] = 1.
    A[iPvnll,iPbrl] = -1.
    A[iPvnll,iVvnll] = -1./Cvnll
    b[iPvnll] = -Vvnl0l_n/Cvnll
#
#
#    Vestkr_condition = xn1k0[iPvnlr] - xn1k0[iPbrr] + Vvnl0r_n/Cvnlr
#    if Vestkr_condition > 0.:
    A[iPvnlr,iPvnlr] = 1.
    A[iPvnlr,iPbrr] = -1.
    A[iPvnlr,iVvnlr] = -1./Cvnlr
    b[iPvnlr] = -Vvnl0r_n/Cvnlr
#
# left/right ventricle compartments
    A[iPvenl,iPvenl] = 1.
    A[iPvenl,iPbrl] = -1.
    A[iPvenl,iVvenl] = -Evenl/Vven0l
    b[iPvenl] = -Evenl
#
    A[iPvenr,iPvenr] = 1.
    A[iPvenr,iPbrr] = -1.
    A[iPvenr,iVvenr] = -Evenr/Vven0r
    b[iPvenr] = -Evenr
#
# third ventricle compartment
    A[iP3v,iP3v] = 1.
    A[iP3v,iPbrl] = -0.5
    A[iP3v,iPbrr] = -0.5
    A[iP3v,iV3v] = -E3v/V3v0
    b[iP3v] = -E3v
#
# aqueduct of Sylvius compartment
    A[iPaos,iPaos] = 1.
    A[iPaos,iPbrl] = -0.5
    A[iPaos,iPbrr] = -0.5
    A[iPaos,iVaos] = -Eaos/Vaos0
    b[iPaos] = -Eaos
#
# fourth ventricle compartment
    A[iP4v,iP4v] = 1.
    A[iP4v,iPbrl] = -0.5
    A[iP4v,iPbrr] = -0.5
    A[iP4v,iV4v] = -E4v/V4v0
    b[iP4v] = -E4v
#
# choose intracranial elastance/compliance model
# 'Ursino' - 'Linninger'
#
    SAS = 'Ursino' # 'Linninger'
#
# cranial/spinal subarachnoid space compartments
#
    if SAS == 'Linninger':
        A[iPcsas,iPcsas] = 1.
        A[iPcsas,iPbrl] = -0.5
        A[iPcsas,iPbrr] = -0.5
        A[iPcsas,iVcsas] = -Ecsas/Vcsas0
        b[iPcsas] = -Ecsas
#
        Bssas = df_params_others.at['lin_Bssas','value']
        Cssas = df_params_others.at['lin_Cssas','value']
        Vssask = xn1k0[iVssas]
        DV = Vssask - Vssas0
        EssasNL = Bssas*DV + Cssas*DV**2
        Essas = Essas + EssasNL
#
        A[iPssas,iPssas] = 1.
        A[iPssas,iVssas] = -Essas/Vssas0
        b[iPssas] = -Essas
    elif SAS == 'Ursino':
        Psas0 = 1333.32*df_params_others.at['urs_Psas0','value']
        ksas = df_params_others.at['urs_kesas','value']
#
        Vcsask0 = xn1k0[iVcsas]
        Vssask0 = xn1k0[iVssas]
#
        PfVk = Psas0*np.exp(ksas*(Vcsask0-Vcsas0))
        A[iPcsas,iPcsas] = 1.
        A[iPcsas,iVcsas] = -ksas*PfVk
        b[iPcsas] = PfVk - ksas*PfVk*Vcsask0
#
        PfVk = Psas0*np.exp(ksas*(Vssask0-Vssas0))
        A[iPssas,iPssas] = 1.
        A[iPssas,iVssas] = -ksas*PfVk
        b[iPssas] = PfVk - ksas*PfVk*Vssask0
    else:
        print(SAS + ' - Intracranial constitutive model not implemented')
#
#
#
# compliant equation for left/right brain parenchyma volume compartments
    A[iPbrl,iPbrl] = -0.5*Cskull
#
    A[iPbrl,iVartl] = 1.
    A[iPbrl,iVcapl] = 1.
    A[iPbrl,iVvnll] = 1.
    A[iPbrl,iVvenl] = 1.
    A[iPbrl,iV3v] = 0.5
    A[iPbrl,iVaos] = 0.5
    A[iPbrl,iV4v] = 0.5
    A[iPbrl,iVcsas] = 0.5
    A[iPbrl,iVbrl] = 1.
    b[iPbrl] = Vtot0l - 0.5*Vbrp0s
#
    A[iPbrr,iPbrr] = -0.5*Cskull
#
    A[iPbrr,iVartr] = 1.
    A[iPbrr,iVcapr] = 1.
    A[iPbrr,iVvnlr] = 1.
    A[iPbrr,iVvenr] = 1.
    A[iPbrr,iV3v] = 0.5
    A[iPbrr,iVaos] = 0.5
    A[iPbrr,iV4v] = 0.5
    A[iPbrr,iVcsas] = 0.5
    A[iPbrr,iVbrr] = 1.
    b[iPbrr] = Vtot0r - 0.5*Vbrp0s
#
########################################################
# MASS CONSERVATION EQUATIONS
########################################################
#
# left/right arterioles compartments
    A[iVartl,iVartl] = 1./dt
    A[iVartl,iQartl] = -1.
    A[iVartl,iQcapl] = 1.
    b[iVartl] = xn0[iVartl]/dt - Qart_ven_const
#
    A[iVartr,iVartr] = 1./dt
    A[iVartr,iQartr] = -1.
    A[iVartr,iQcapr] = 1.
    b[iVartr] = xn0[iVartr]/dt - Qart_ven_const
#
# left/right capillaries compartments
    A[iVcapl,iVcapl] = 1./dt
    A[iVcapl,iQcapl] = -1.
    A[iVcapl,iQvnll] = 1.
    A[iVcapl,iQbr1l] = 1.
    b[iVcapl] = xn0[iVcapl]/dt - Qcap_br_const
#
    A[iVcapr,iVcapr] = 1./dt
    A[iVcapr,iQcapr] = -1.
    A[iVcapr,iQvnlr] = 1.
    A[iVcapr,iQbr1r] = 1.
    b[iVcapr] = xn0[iVcapr]/dt - Qcap_br_const
#
# left/right venules compartments
    A[iVvnll,iVvnll] = 1./dt
    A[iVvnll,iQvnll] = -1.
    A[iVvnll,iQvnl] = 1.
    b[iVvnll] = xn0[iVvnll]/dt
#
    A[iVvnlr,iVvnlr] = 1./dt
    A[iVvnlr,iQvnlr] = -1.
    A[iVvnlr,iQvnr] = 1.
    b[iVvnlr] = xn0[iVvnlr]/dt
#
# left/right ventricle compartments
    A[iVvenl,iVvenl] = 1./dt
    A[iVvenl,iQbr2l] = -1.
    A[iVvenl,iQ3vl] = 1.
    b[iVvenl] = xn0[iVvenl]/dt + Qart_ven_const + Qbr_ven_const
#
    A[iVvenr,iVvenr] = 1./dt
    A[iVvenr,iQbr2r] = -1.
    A[iVvenr,iQ3vr] = 1.
    b[iVvenr] = xn0[iVvenr]/dt + Qart_ven_const + Qbr_ven_const
#
# third ventricle compartment
    A[iV3v,iV3v] = 1./dt
    A[iV3v,iQ3vl] = -1.
    A[iV3v,iQ3vr] = -1.
    A[iV3v,iQaos] = 1.
    b[iV3v] = xn0[iV3v]/dt
#
# aqueduct of Sylvius compartment
    A[iVaos,iVaos] = 1./dt
    A[iVaos,iQaos] = -1.
    A[iVaos,iQ4v] = 1.
    b[iVaos] = xn0[iVaos]/dt
#
# fourth ventricle compartment
    A[iV4v,iV4v] = 1./dt
    A[iV4v,iQ4v] = -1.
    A[iV4v,iQcsas] = 1.
    b[iV4v] = xn0[iV4v]/dt
#
# cranial subarachnoid space compartment
    A[iVcsas,iVcsas] = 1./dt
    A[iVcsas,iQcsas] = -1.
    A[iVcsas,iQssas] = 1.
    A[iVcsas,iQspsss] = 1.
    b[iVcsas] = xn0[iVcsas]/dt
#
# spinal subarachnoid space compartment
    A[iVssas,iVssas] = 1./dt
    A[iVssas,iQssas] = -1.
    b[iVssas] = xn0[iVssas]/dt
#
# INFUSION TEST MANAGEMENT
#
    Tend_inf = Tini_inf + DTinf
#
    if (tn>Tini_inf) and (tn<=Tend_inf):
        Qinf = Vinf/DTinf
        b[iVssas] = b[iVssas] + Qinf
#
# left/right brain parenchyma compartments
    A[iVbrl,iVbrl] = 1./dt
    A[iVbrl,iQbr1l] = -1.
    A[iVbrl,iQbr2l] = 1.
    b[iVbrl] = xn0[iVbrl]/dt + Qcap_br_const - Qbr_ven_const
#
    A[iVbrr,iVbrr] = 1./dt
    A[iVbrr,iQbr1r] = -1.
    A[iVbrr,iQbr2r] = 1.
    b[iVbrr] = xn0[iVbrr]/dt + Qcap_br_const - Qbr_ven_const
#
    return A, b
#
#
#
def set_boundary_data(files,plot):
#
# read boundary data
#
    input_boundary_data = []
    for file in files:
        d = np.loadtxt(file, dtype=float)
        tart = d[:,0] - d[0,0]
        qart = d[:,2]
        part = d[:,4]
        curve = np.column_stack([tart,qart,part])
        input_boundary_data.append(curve)
    mean_boundary_data = np.zeros(input_boundary_data[0].shape)
    for curve in input_boundary_data:
        mean_boundary_data = mean_boundary_data + curve
    mean_boundary_data = mean_boundary_data/len(input_boundary_data)
    #
    if plot:
        fig, ax = plt.subplots(nrows=1, ncols=2,figsize=(15,5))
#
        ax[0].plot(mean_boundary_data[:,0],mean_boundary_data[:,2],c='k',lw=5)
        for curve in input_boundary_data:
            ax[0].plot(curve[:,0],curve[:,2])
        ax[1].plot(mean_boundary_data[:,0],mean_boundary_data[:,1],c='k',lw=5)
        for curve in input_boundary_data:
            ax[1].plot(curve[:,0],curve[:,1])
        plt.show()
    return mean_boundary_data
#
#
#
def set_initial_condition(restart,resfile,ndim):
    if restart==1:
        last_line = np.loadtxt(resfile,ndmin=2)[-1,:]
        x0 = np.array(last_line[1:])
        t0 = np.array(last_line[0])
    else:
        x0 = np.zeros(ndim)
        t0 = 0.0
    return t0, x0
#
def set_initial_condition_mean(restart,resfile,resfile_mean,ndim,ndim_c):
    if restart==1:
        last_line = np.loadtxt(resfile,ndmin=2)[-1,:]
        x0 = np.array(last_line[1:])
        t0 = np.array(last_line[0])
#
        last_line_mean = np.loadtxt(resfile_mean,ndmin=2)[-1,:]
        x0_mean = np.array(last_line_mean[1:])
#
    else:
        x0 = np.zeros(ndim)
        x0_mean = np.zeros(ndim_c+ndim)
        t0 = 0.0
#    
    return t0, x0, x0_mean
#
def system_ctrl(df_params_vasculature,df_params_ctrl,xn0_c,xini,dt_c,ndim,control):
#
    iQartl  = 1 #
    iVartl  = 2 #
    iQcapl  = 4 #
    iVcapl  = 5 #
    iQvnll  = 7 #
    iVvnll  = 8 #
    iQartr  = 18 #
    iVartr  = 19 #
    iQcapr  = 21 #
    iVcapr  = 22 #
    iQvnlr  = 24 #
    iVvnlr  = 25 #
#
# VOLUME RATIOS FOR VASCULAR RESISTANCE CHANGES
#
    iVartl_c = 0 + ndim
    iVcapl_c = 1 + ndim
    iVvnll_c = 2 + ndim
    iVartr_c = 3 + ndim
    iVcapr_c = 4 + ndim
    iVvnlr_c = 5 + ndim
#
# VASCULAR COMPLIANCES
#
    iCartl_c = 6 + ndim
    iCcapl_c = 7 + ndim
    iCvnll_c = 8 + ndim
    iCartr_c = 9 + ndim
    iCcapr_c = 10 + ndim
    iCvnlr_c = 11 + ndim
#
    Cartl = df_params_vasculature.at['Cart','left']
    Ccapl = df_params_vasculature.at['Ccap','left']
    Cvnll = df_params_vasculature.at['Cvnl','left']
    Cartr = df_params_vasculature.at['Cart','right']
    Ccapr = df_params_vasculature.at['Ccap','right']
    Cvnlr = df_params_vasculature.at['Cvnl','right']
#
    fDCa1 = df_params_ctrl.at['DCa1','value']
    fDCa2 = df_params_ctrl.at['DCa2','value']
    tau  = df_params_ctrl.at['tau','value']
    Gain = df_params_ctrl.at['Gain','value']
#
# get reference values from file or from initial condition
#
    ref_from_initial_condition = True
#
    if ref_from_initial_condition:
        Qartl_ref = xini[iQartl]
        Qcapl_ref = xini[iQcapl]
        Qvnll_ref = xini[iQvnll]
        Qartr_ref = xini[iQartr]
        Qcapr_ref = xini[iQcapr]
        Qvnlr_ref = xini[iQvnlr]
    #
        Vartl_ref = xini[iVartl]
        Vcapl_ref = xini[iVcapl]
        Vvnll_ref = xini[iVvnll]
        Vartr_ref = xini[iVartr]
        Vcapr_ref = xini[iVcapr]
        Vvnlr_ref = xini[iVvnlr]
    else:
        Qartl_ref = df_params_ctrl.at['Qartl_ref','value']
        Qcapl_ref = df_params_ctrl.at['Qcapl_ref','value']
        Qvnll_ref = df_params_ctrl.at['Qvnll_ref','value']
        Qartr_ref = df_params_ctrl.at['Qartr_ref','value']
        Qcapr_ref = df_params_ctrl.at['Qcapr_ref','value']
        Qvnlr_ref = df_params_ctrl.at['Qvnlr_ref','value']
    #
        Vartl_ref = df_params_ctrl.at['Vartl_ref','value']
        Vcapl_ref = df_params_ctrl.at['Vcapl_ref','value']
        Vvnll_ref = df_params_ctrl.at['Vvnll_ref','value']
        Vartr_ref = df_params_ctrl.at['Vartr_ref','value']
        Vcapr_ref = df_params_ctrl.at['Vcapr_ref','value']
        Vvnlr_ref = df_params_ctrl.at['Vvnlr_ref','value']
#
    xn1_c = np.copy(xn0_c)
#
    if control == 1:
        dtst = dt_c/tau
#
        xc_artl = (xn0_c[iQartl] - Qartl_ref)/Qartl_ref
        xc_capl = (xn0_c[iQcapl] - Qcapl_ref)/Qcapl_ref
        xc_vnll = (xn0_c[iQvnll] - Qvnll_ref)/Qvnll_ref
        xc_artr = (xn0_c[iQartr] - Qartr_ref)/Qartr_ref
        xc_capr = (xn0_c[iQcapr] - Qcapr_ref)/Qcapr_ref
        xc_vnlr = (xn0_c[iQvnlr] - Qvnlr_ref)/Qvnlr_ref
#
        s_artl = sigma_c(Cartl,fDCa1,fDCa2,Gain,xc_artl)
        s_capl = sigma_c(Ccapl,fDCa1,fDCa2,Gain,xc_capl)
        s_vnll = sigma_c(Cvnll,fDCa1,fDCa2,Gain,xc_vnll)
        s_artr = sigma_c(Cartr,fDCa1,fDCa2,Gain,xc_artr)
        s_capr = sigma_c(Ccapr,fDCa1,fDCa2,Gain,xc_capr)
        s_vnlr = sigma_c(Cvnlr,fDCa1,fDCa2,Gain,xc_vnlr)
#
        xn1_c[iCartl_c] = (xn0_c[iCartl_c] + dtst*s_artl) / (1+dtst)
        xn1_c[iCcapl_c] = (xn0_c[iCcapl_c] + dtst*s_capl) / (1+dtst)
        xn1_c[iCvnll_c] = (xn0_c[iCvnll_c] + dtst*s_vnll) / (1+dtst)
        xn1_c[iCartr_c] = (xn0_c[iCartr_c] + dtst*s_artr) / (1+dtst)
        xn1_c[iCcapr_c] = (xn0_c[iCcapr_c] + dtst*s_capr) / (1+dtst)
        xn1_c[iCvnlr_c] = (xn0_c[iCvnlr_c] + dtst*s_vnlr) / (1+dtst)
    #
        fartl = Vartl_ref / xn0_c[iVartl]
        fcapl = Vcapl_ref / xn0_c[iVcapl]
        fvnll = Vvnll_ref / xn0_c[iVvnll]
        fartr = Vartr_ref / xn0_c[iVartr]
        fcapr = Vcapr_ref / xn0_c[iVcapr]
        fvnlr = Vvnlr_ref / xn0_c[iVvnlr]
#
        xn1_c[iVartl_c] = fartl #factor_R(fartl)
        xn1_c[iVcapl_c] = fcapl #factor_R(fcapl)
        xn1_c[iVvnll_c] = fvnll #factor_R(fvnll)
        xn1_c[iVartr_c] = fartr #factor_R(fartr)
        xn1_c[iVcapr_c] = fcapr #factor_R(fcapr)
        xn1_c[iVvnlr_c] = fvnlr #factor_R(fvnlr)
    else:
        xn1_c[iCartl_c] = Cartl
        xn1_c[iCcapl_c] = Ccapl
        xn1_c[iCvnll_c] = Cvnll
        xn1_c[iCartr_c] = Cartr
        xn1_c[iCcapr_c] = Ccapr
        xn1_c[iCvnlr_c] = Cvnlr
    #
        xn1_c[iVartl_c] = 1.
        xn1_c[iVcapl_c] = 1.
        xn1_c[iVvnll_c] = 1.
        xn1_c[iVartr_c] = 1.
        xn1_c[iVcapr_c] = 1.
        xn1_c[iVvnlr_c] = 1.
#
    return xn1_c
#
def sigma_c(Can,fDCa1,fDCa2,Gain,x):
    if x<0.:
        DCa = fDCa1*Can
    else:
        DCa = fDCa2*Can
    ks = 0.25*DCa
#
#    print(Gain,x,ks)
    expGxk = np.exp(Gain*x/ks)
    s = (Can+0.5*DCa) +(Can-0.5*DCa)*expGxk
    s = s/(1+expGxk)
    return s
#
def factor_R(f):
    factor_lower = 0.1
    factor_upper = 10.
    if f < factor_lower:
        factor = factor_lower
    elif f > factor_upper:
        factor = factor_upper
    else:
        factor = f
    return factor

def check_volumes(x):
    x_checked = x.copy()
#
    iVartl  = 2 #
    iVcapl  = 5 #
    iVvnll  = 8 #
    iVartr  = 19 #
    iVcapr  = 22 #
    iVvnlr  = 25 #
    iVbrr   = 29 #
    iVvenr  = 32 #
    iV3v    = 35 #
    iVaos   = 38 #
    iV4v    = 41 #
    iVcsas  = 44 #
    iVssas  = 47 #
#
    indexes = [iVartl,iVcapl,iVvnll,iVartr,iVcapr,iVvnlr,iVbrr,iVvenr,iV3v,iVaos,iV4v,iVcsas,iVssas]
#
    for index in indexes:
        if x[index] < 0.:
            x_checked[index] = 0.
#
    return x_checked

def boundary_data(curve,t):
    if t<curve[0,0]:
        value = curve[0,2]
    elif t>curve[-1,0]:
        value = curve[-1,2]
    else:
        value = np.interp(t,curve[:,0],curve[:,2])
    return value
