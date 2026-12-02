# -*- coding: utf-8 -*-
"""
Created on Mon Nov 16 08:21:09 2026

@author: Ale
"""

import time
from datetime import datetime
import torch
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt

from VMC.FCC_lattice_He import FCC
from VMC.new_methods.class_and_functions.Neural_Networks_models import Analytical_WaveFunction_Coulomb_gas, Slater_Jastrow_WaveFunction_Coulomb_gas
from VMC.new_methods.class_and_functions.sampler import Sampler
# from VMC.new_methods.class_and_functions.Training import training_NN_VMC
from VMC.new_methods.class_and_functions.Potential_energy_list import Coulomb_periodic_potential
from VMC.new_methods.class_and_functions.utils import print_values_on_log
from VMC.new_methods.class_and_functions.Energy import compute_energy_local
import gc


torch.set_default_dtype(torch.float64)
# file=None
# switch_power="3"
file_changer="_run_only_Slater_14_particles"
file_name="VMC/new_methods/electron_gas_pbc/VMC/GS_energy_estimation_VMC_e_gas_pbc_log_file" +file_changer + ".txt"
checkpoint_name="VMC/new_methods/electron_gas_pbc/VMC/checkpoint_Coul_gas" + file_changer + ".pth"

file=open(file_name, "w")
problem_under_study="VMC Neural Network Estimation of the Ground State Energy of electron Coulomb gas"
# device = torch.device("cuda")
device=torch.device("cpu")
if device.type == "cuda":
    torch.cuda.init()
    

print(f"Dispositivo utilizzato: {device}")

start_datetime=datetime.now()
start=time.time()


kinetic_factor=0.5


seed = 13#123#1445#123#123423#8
print(f"Seed: {seed:d}\n")
torch.manual_seed(seed)

n_particles=14
n_part_up=7
# n_part_down=
dimension=3
# coordinates=dimension*n_particles
diag_shift=1e-2
start_delta_finder=20
MC_samples=1000
batch=200
sweep_per_save=4
epochs=60
delta=1.0
learning_rate=2e-3
reg_param=0.0
# switch_power=int(switch_power)

# single_particle_move=True
exp_function=True
pbc_cond=True
# time_control=True


energy_per_rs=[]
energy_std_per_rs=[]
V_per_rs=[]
T_per_rs=[]
A_param_per_rs=[]

# rs_values=np.linspace(0.1, 100,101)
# rs_values=np.array([1., 2., 3., 4., 5., 7.5, 10., 15., 20., 30., 50., 75., 100., 200., 500.])
rs_values=np.array([0.01, 0.1, 0.5, 1., 3., 10., 20., 100.,])
# rs_values=np.array([0.0001, 0.001, 0.01,  1., 10.,])
# rs_values=0.01

for i in range(np.size(rs_values)):
    rs=rs_values[i]
    
    density=1/(4*np.pi*(rs**3)/3)
    
    conf_part, Length_box=FCC(density, n_particles)
    Length_box_numpy=Length_box.numpy()
    Length_box_half_numpy=Length_box_numpy/2.0
    starting_config=conf_part.reshape(-1)
    
    
    info_Coulomb_pbc={
        "n_max": 12,
        "alpha": 3/Length_box,
        "length_box_pbc": Length_box
        }
    pot_Coul_info=[Coulomb_periodic_potential, info_Coulomb_pbc]
    
    V_coul_test=Coulomb_periodic_potential(conf_part.unsqueeze(0), n_max=10, alpha=3/Length_box, length_box_pbc=Length_box)
    print(f"Madelung: {(V_coul_test).item()*rs/n_particles:}")
    potentials=[pot_Coul_info]
    energy_info=[kinetic_factor, potentials]
    
    # A_parameter_fixed=1/np.sqrt(4*np.pi*density)
    # A_parameter_fixed=np.array([0.65, 0.65, 1.05, 2.15, 3.2, 8.5])
    # F_parameter_fixed=np.array([0.75, 0.75, 0.50, 0.43, 0.41, 0.40])
    energy_values=[]
    energy_std_values=[]
    V_values=[]
    T_values=[]
    
    A_reference=1/np.sqrt(4*np.pi*density)
    A=A_reference
    # A=np.linspace(0.1*A_reference,10*A_reference, 21)
    for k in range(np.size(A)):
        A_parameter=A#[k]
        print(f"rs: {rs}")
        file.write(f"rs: {rs}\n")
        print(f"Length box: {Length_box_numpy}")
        file.write(f"Length box: {Length_box_numpy}\n")
        print(f"A parameter: {A_parameter}\n")
        file.write(f"A parameter: {A_parameter}\n\n")
        # A_parameter=A_parameter_fixed
        # F_parameter=np.sqrt(A_parameter)#F_parameter_fixed[i]
        # model_Coul_gas=Analytical_WaveFunction_Coulomb_gas(dimension, Length_box, parameter_A=A_parameter, parameter_F=F_parameter)
        model_Coul_gas=Slater_Jastrow_WaveFunction_Coulomb_gas(n_particles, n_part_up, dimension, Length_box, parameter_A=A_parameter)
        sampler=Sampler(n_particles=n_particles, dimension=dimension, 
                        pbc_cond=pbc_cond, length_box_pbc=Length_box,
                        exp_function=exp_function)
        
        delta=sampler.delta_finder(model_Coul_gas, starting_config, delta, file=file, burned_sweep=1000)
        
        current_config, acceptance_ratio=sampler.metropolis_sampling_parallel_walkers_batch(model_Coul_gas, starting_config, delta, 
                                MC_samples, batch,sweep_per_save, burned_sweep=1000, save_data=True, file=file)
        
        
        data=compute_energy_local(model_Coul_gas, current_config, kinetic_factor, potentials,
                                  exp_function, n_particles, file)
        energy_values.append(data[1])
        energy_std_values.append(data[2])
        V_values.append(data[4])
        T_values.append(data[5])
    
    pos_min=np.argmin(energy_values)
    energy_per_rs.append(energy_values[pos_min])
    energy_std_per_rs.append(energy_std_values[pos_min])
    V_per_rs.append(V_values[pos_min])
    T_per_rs.append(T_values[pos_min])
    A_param_per_rs.append(A)#[pos_min])

end_datetime=datetime.now()
end=time.time()
elapsed=end-start
hours, remainder=divmod(elapsed, 3600)
minutes, seconds=divmod(remainder, 60)
print(f"\nRun started at: {start_datetime.strftime('%d/%m/%Y %H:%M:%S')}")
print(f"Run finished at: {end_datetime.strftime('%d/%m/%Y %H:%M:%S')}")
print(f"\nElapsed time: {hours:.0f} hh {minutes:.0f} mm {seconds:.2f} ss\n")
if file is not None:
    file.write(f"\nRun started at: {start_datetime.strftime('%d/%m/%Y %H:%M:%S')}\n")
    file.write(f"Run finished at: {end_datetime.strftime('%d/%m/%Y %H:%M:%S')}\n")
    file.write(f"\nElapsed time: {hours:.0f} hh {minutes:.0f} mm {seconds:.2f} ss\n")
    file.close()


input_data=(n_particles, rs_values)
output_data=(energy_per_rs, energy_std_per_rs, V_per_rs, T_per_rs, A_param_per_rs)
torch.save({
    "input_data": input_data,
    "output_data": output_data,
}, checkpoint_name)
print(f"checkpoint name:\n{checkpoint_name}\n")

