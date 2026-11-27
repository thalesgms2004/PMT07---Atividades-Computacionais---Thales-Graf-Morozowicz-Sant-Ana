#Atividade Computacional #1 - Thales Graf Morozowicz Sant'Ana
#Data de Entrega: 27/11/26

#Uma placa de espessura L possui uma distribuição de temperatura no seu interior
#Na condição inicial, em x=0, T=T0, e em x=L, T=TL
#No instante t=0, a face x=L é isolada e x=0 continua a T=T0
#Calcular a distribuição adimensional de temperatura (T-T0)/(TL-T0) em função de x/L e de alpha*t/(L^2)
#Continuar o cálculo até que (T-T0)/(TL-T0) em x=L abaixe de 0.5

import numpy as np
import matplotlib.pyplot as plt

#First parameters:
L = 1 #[m/m]
N = 20 #[-]
dx = L/N #[m/m]
dt_ = [dx*dx/4, dx*dx*2] #[s/s]

#For plotting the graph:
x_nodes = np.zeros(N)
x_nodes[0] = dx/2
for i in range(N-1):
    x_nodes[i+1] = x_nodes[i]+dx
x_axis = np.zeros(N+2)
x_axis[0] = 0 
x_axis[N+1] = L
for i in range(N):
    x_axis[i+1] = x_nodes[i]
color = ['r', 'g', 'b']
temp = np.zeros((3,N+2))

#Loop for different timesteps:
for h in range(2):
    #Numerical parameters:
    dt = dt_[h]
    
    #Loop for different methods of temporal march
    f_ = [0.0, 0.5, 1.0] #Explicit, Crank-Nicolson, Implicit
    method_ = ["Explicit", "Crank-Nicolson", "Implicit"]
    for k in range(3):
        f = f_[k]
        method = method_[k]

        #Boundary conditions:
        #Initial condition
        Ti = x_nodes.copy()
        #x=0 => T=T0
        T0 = 0.0 #[ºC]
        spa0 = -2*f/dx
        sca0 = 2*T0/dx
        #x=L => q=0
        spaL = 0
        scaL = 0

        #Coefficients:
        Tp0 = Ti.copy()
        spa = np.zeros(N)
        spa[0] = spa0 #Boundary condition aditionaal source term
        spa[N-1] = spaL #Boundary condition aditionaal source term
        sca = np.zeros(N)
        sca[0] = sca0 #Boundary condition aditionaal source term
        sca[N-1] = scaL #Boundary condition aditionaal source term
        
        ae = f/dx
        Ae = np.full(N,ae)
        Ae[N-1] = 0 #Last volume has no eastern neighbor
        aw = f/dx
        Aw = np.full(N,aw)
        Aw[0] = 0 #First volume has no western neighbor
        Ap0 = np.full(N,dx/dt)
        Ap = Ae+Aw+Ap0-spa
        b = np.zeros(N)
        for i in range(N-2):
            b[i+1] = (Ap0[i+1]-(2*(1-f))/dx)*Tp0[i+1]+((1-f)/dx)*(Tp0[i]+Tp0[i+2])+sca[i+1]
        b[0] = (Ap0[0]-(3*(1-f))/dx)*Tp0[0]+((1-f)/dx)*Tp0[1]+sca[0] #There's no i-1 for i = 0
        b[N-1] = (Ap0[N-1]-(1*(1-f))/dx)*Tp0[N-1]+((1-f)/dx)*Tp0[N-2]+sca[N-1] #There's no i+1 for i = N-1
        
        #TDMA
        #ai*Ti = bi*Ti+1 + ci*Ti-1 + di
        Ai = Ap
        Bi = Ae
        Ci = Aw
        Di = b
        #Ti = Pi*Ti+1 + Qi
        #Pi = bi/(ai - ci*Pi-1); Qi = (di + ci*Qi-1)/(ai - ci*Pi-1)
        P2 = Bi[0]/Ai[0] #c2 = 0
        Q2 = Di[0]/Ai[0] #c2 = 0   
        #Coefficients:
        P = np.zeros(N)
        P[0] = P2
        Q = np.zeros(N)
        Q[0] = Q2
        T = np.full(N, Ti) #Initial condition

        t_counter = 0
        #Temporal march:
        while T[N-1] >= 0.5 and abs(T[N-1]) < 1e5:
            #Finind P,Q pairs:
            for i in range(N-1):
                #Pi = bi/(ai - ci*Pi-1)
                P[i+1] = Bi[i+1]/(Ai[i+1]-Ci[i+1]*P[i])
                #Qi = (di + ci*Qi-1)/(ai - ci*Pi-1)
                Q[i+1] = (Di[i+1]+Ci[i+1]*Q[i])/(Ai[i+1]-Ci[i+1]*P[i])
            #Finding temperatures:
            T[N-1] = Q[N-1] #For the last volume, P = 0
            #Ti = Pi*Ti+1 + Qi
            for i in range(N-1):
                T[N-2-i] = P[N-2-i]*T[N-1-i]+Q[N-2-i]
            #Updating temperatures and di:
            Tp0 = T.copy()
            for i in range(N-2):
                Di[i+1] = (Ap0[i+1]-(2*(1-f))/dx)*Tp0[i+1]+((1-f)/dx)*(Tp0[i]+Tp0[i+2])+sca[i+1]
            Di[0] = (Ap0[0]-(3*(1-f))/dx)*Tp0[0]+((1-f)/dx)*Tp0[1]+sca[0] #There's no i-1 for i = 0
            Di[N-1] = (Ap0[N-1]-(1*(1-f))/dx)*Tp0[N-1]+((1-f)/dx)*Tp0[N-2]+sca[N-1] #There's no i+1 for i = N-1 
            #Updating P2 and Q2:
            P[0] = Bi[0]/Ai[0]
            Q[0] = Di[0]/Ai[0]
            T_axis = np.zeros(N+2)
            T_axis[0] = T0
            for i in range(N):
                T_axis[i+1] = T[i]
            T_axis[N+1] = T[N-1]
            t_counter = t_counter+dt
        plt.plot(x_axis, T_axis, marker='s', color=f'{color[k]}', zorder=2, label=f'{method}; Final time: {t_counter:.3f}')
        for i in range(N+2):
            temp[k][i] = T_axis[i]
    plt.plot(x_axis, x_axis, marker='.', color='k', zorder=1, label='Initial condition')
    print(f'Final profile for dt = {dt:.6f}:')
    print('(E = Explicit; CN = Crank-Nicolson; I = Implicit)')
    for i in range(N+2):
        print(f'x* = {x_axis[i]:.3f}; E = {temp[0][i]:.4f}; CN = {temp[1][i]:.4f}; I = {temp[2][i]:.4f};')
    print()
    plt.title(f'dt={dt:.6f}')
    plt.xlabel('x*')
    plt.ylabel('Theta')
    plt.legend()
    plt.show()
