# -*- coding: utf-8 -*-
"""
Created on Wed Nov 25 15:31:31 2026

@author: Ale
"""

import time
from datetime import datetime
import torch
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt

from VMC.FCC_lattice_He import FCC
from VMC.new_methods.class_and_functions.Neural_Networks_models import Neural_Network_Coulomb_electron_gas
from VMC.new_methods.class_and_functions.sampler import Sampler
from VMC.new_methods.class_and_functions.Training import training_NN_VMC
from VMC.new_methods.class_and_functions.Potential_energy_list import Coulomb_periodic_potential
from VMC.new_methods.class_and_functions.utils import print_values_on_log
from VMC.new_methods.class_and_functions.Energy import compute_energy_local
import gc



torch.set_default_dtype(torch.float64)
# file=None
switch_power="2"
# file_changer="_run1_switch_power_"+switch_power
file_changer=""
file_name="VMC/new_methods/electron_gas_pbc/NNVMC/GS_energy_estimation_NN_VMC_Coulomb_gas_pbc_log_file" +file_changer + ".txt"
checkpoint_name="VMC/new_methods/electron_gas_pbc/NNVMC/checkpoint_Coulomb_pbc" + file_changer + ".pth"

file=open(file_name, "w")
problem_under_study="NNVMC Neural Network Estimation of the Ground State Energy of electron Coulomb gas"
# device = torch.device("cuda")
device=torch.device("cpu")
if device.type == "cuda":
    torch.cuda.init()
    

print(f"Dispositivo utilizzato: {device}")

start_datetime=datetime.now()
start=time.time()


kinetic_factor=0.5


# seed = 13#123#1445#123#123423#8
# print(f"Seed: {seed:d}\n")
# torch.manual_seed(seed)


n_particles=14
n_particles_up=7
dimension=3
# coordinates=dimension*n_particles
diag_shift=1e-2
start_delta_finder=20
MC_samples=1000
batch=200
sweep_per_save=4
epochs=200
delta=1.0
learning_rate=2e-3
reg_param=0.0
switch_power=int(switch_power)

# single_particle_move=True
exp_function=True
pbc_cond=True
time_control=True

rs=1.0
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



layers_parallel=([1, 32, 32, 1])
activations_parallel=(nn.Softplus(), nn.Softplus(), nn.Identity())
layers_antiparallel=([1, 32, 32, 1])
activations_antiparallel=(nn.Softplus(), nn.Softplus(), nn.Identity())


log_data={
    "Problem under study": problem_under_study,
    "System studied under periodic boundary conditions": pbc_cond,
    "Exponential function learning: f_NN=log(Psi)": exp_function,
    "Energy clipping controlled by epoch": time_control,
    "Density of system": [density, "r_0^-3"],
    "Number of particles": n_particles,
    "Number of dimensions": dimension,
    "Length of periodic virtual box": [Length_box, "r_0"],
    "Total epochs of training": epochs,
    "Monte Carlo samples": MC_samples,
    "Batch used": batch,
    "Configurations swept per save": sweep_per_save,
    "MinSR diagonalization parameter": diag_shift,
    "Regularization parameter SGD": reg_param,
    "Power of switch function": switch_power
    
    }

print_values_on_log(log_data, file=file)


model_NN_Coul_gas=Neural_Network_Coulomb_electron_gas(n_particles, n_particles_up, dimension, Length_box, switch_power,
                                                      layers_parallel, activations_parallel, layers_antiparallel, activations_antiparallel)


sampler=Sampler(n_particles=n_particles, dimension=dimension, 
                pbc_cond=pbc_cond, length_box_pbc=Length_box,
                exp_function=exp_function)



optimizer=torch.optim.SGD(model_NN_Coul_gas.parameters(), lr=learning_rate, weight_decay=reg_param)
# scheduler=None
scheduler = torch.optim.lr_scheduler.StepLR(
    optimizer,
    step_size=25,  # Every 50 epochs
    gamma=0.7      # Multiply LR by 0.1
)

# checkpoint = torch.load("VMC/new_methods/checkpoint_He_pbc.pth", map_location=device, weights_only=True)
# model_He.load_state_dict(checkpoint["model_state_dict"])

output_values=training_NN_VMC(model_NN_Coul_gas, sampler, epochs, 
                    starting_config, delta, energy_info,
                    MC_samples, batch, sweep_per_save,
                    start_delta_finder, time_control, 
                    optimizer, scheduler, diag_shift, file)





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
#%%
input_keys=["problem_under_study", "n_particles", "n_particles_up", "dimension", "starting_config", "energy_info",
            "layers", "activations", "epochs", "MC_samples", "batch", "sweep_per_save",
            "diag_shift", "reg_param", "exp_function", "time_control", "pbc_cond",
            "rs", "density", "Length_box", "switch_power"]

                                   
input_values=(problem_under_study, n_particles, n_particles_up, dimension, starting_config, energy_info,
              [layers_parallel, layers_antiparallel], [activations_parallel, activations_antiparallel], epochs, MC_samples, batch, sweep_per_save,
              diag_shift, reg_param, exp_function, time_control, pbc_cond, rs, density, Length_box, switch_power)
input_data=dict(zip(input_keys, input_values))

output_keys=["local_energies", "energy_mean_list", "energy_std_dev_list", "energy_stoch_err_list",
             "T_mean_list", "V_mean_list", "delta_list", "acceptance_ratio_list",
             "current_config", "grad_list", "lr_list", "fraction_nonfinite_values_list",
             "fraction_clipped_values_list", "control_list",
             "T_mean_grad_list", "energy_mean_grad_list",
             "T_mean_JF_list", "energy_mean_JF_list"]
output_data=dict(zip(output_keys, output_values))

torch.save({
    "model_state_dict": model_NN_Coul_gas.state_dict(),
    "optimizer_state_dict": optimizer.state_dict(),
    # "scheduler_state_dict": scheduler.state_dict(),
    "epochs_completed": epochs,
    "learning_rate": learning_rate,
    "input_data": input_data,
    "output_data": output_data,
}, checkpoint_name)


print(f"file name:\n{file_name}\n")
print(f"checkpoint name:\n{checkpoint_name}\n")
