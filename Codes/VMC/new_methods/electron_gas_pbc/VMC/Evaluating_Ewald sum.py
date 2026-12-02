# -*- coding: utf-8 -*-
"""
Created on Fri Nov 13 04:07:36 2026

@author: Ale
"""
from VMC.FCC_lattice_He import FCC
from VMC.new_methods.class_and_functions.Potential_energy_list import Coulomb_periodic_potential, Coulomb_periodic_potential_simple
from VMC.new_methods.class_and_functions.Potential_energy_list import Lennard_jones_potential
import torch
import time
from datetime import datetime

start_datetime=datetime.now()
start=time.time()
rs=1
n_particles=32
n_config=1000
density=1/(4*torch.pi*rs**3/3)#10 #rho=#part/r_0^3 con r_0 bohr radius
n_max=20
# alpha=0.3

conf_part, Length_box=FCC(density, n_particles)
conf_part=conf_part.unsqueeze(0)
conf_part2=torch.cat([conf_part, conf_part])

conf_random = torch.rand(
    n_config,
    n_particles,
    3,
    dtype=torch.float64
) * Length_box


alpha=3/Length_box

conf_perturbed = conf_part.clone()

conf_perturbed = 0.01 * torch.randn_like(conf_perturbed)

# conf_perturbed = torch.remainder(conf_perturbed, Length_box)

data=Coulomb_periodic_potential(conf_random, n_max, alpha, length_box_pbc=Length_box)
# V=Lennard_jones_potential(conf_part.unsqueeze(0), sigma=2.556, eps=10.4, pbc_cond=True, length_box_pbc=Length_box, r_tilde=0.0)
# print(f"V_coul:\n{(V_coul).numpy()}")
V_coul=data[0]
V_real=data[1]
V_recipr=data[2]
V_self=data[3]
V_backg=data[4]

print(f"number particles: {n_particles: d}")
print(f"Lenght box: {Length_box.item()}")
# print(f"V_coul: {(V_coul.mean()).item()*rs/n_particles:}")
print(f"V_coul: {V_coul.mean():}")
print("Std potential:", V_coul.std().item())
print("Real mean:", data[1].mean().item())
print("Reciprocal mean:", data[2].mean().item())
print("Self:", data[3].mean().item())
print("Background:", data[4].mean().item())

# print(f"V_real: {V_real.item()}")
# print(f"V_recipr: {V_recipr.item()}")
# print(f"V_self: {V_self.item()}")
# print(f"V_backg: {V_backg.item()}")
# print(f"V_coul: {(data).item():}")
end_datetime=datetime.now()
end=time.time()
elapsed=end-start
hours, remainder=divmod(elapsed, 3600)
minutes, seconds=divmod(remainder, 60)
print(f"\nRun started at: {start_datetime.strftime('%d/%m/%Y %H:%M:%S')}")
print(f"Run finished at: {end_datetime.strftime('%d/%m/%Y %H:%M:%S')}")
print(f"\nElapsed time: {hours:.0f} hh {minutes:.0f} mm {seconds:.2f} ss\n")