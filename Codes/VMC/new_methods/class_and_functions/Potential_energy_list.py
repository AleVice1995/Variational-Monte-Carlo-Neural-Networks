# -*- coding: utf-8 -*-
"""
Created on Mon Oct 26 10:20:10 2026

@author: Ale
"""

import torch
import torch.nn as nn
import numpy as np
from torch.func import vmap, jacrev, functional_call, hessian
from torch.func import jvp
from itertools import product
import numpy as np



def HO_potential(x, HO_factor_molt=0.5, *args, **kwargs):
    return HO_factor_molt*torch.sum(x**2, dim=1, keepdim=True)
    
# def Lennard_jones_potential(x, sigma, eps, pbc_cond=False, length_box_pbc=0,r_tilde=0.0, *args, **kwargs):
    
#     L=length_box_pbc
#     r_cut=length_box_pbc/2
#     x=x.reshape(x.shape[0],-1,3)
#     n_particles=x.shape[1]
    
#     V = torch.zeros(
#         (x.shape[0], 1),
#         dtype=x.dtype,
#         device=x.device
#     )
#     for i in range(n_particles):
#         for j in range(i+1,n_particles):
#             coords=x[:,i,:]-x[:,j,:]
#             if pbc_cond:
#                 coords=coords-L*(coords/L).round()
#             r_squared=torch.sum(coords**2, dim=1, keepdim=True) #this is the modulus square of distance
#             r_squared=torch.where(r_squared<r_tilde**2, r_tilde**2, r_squared)
#             if pbc_cond:
#                 particles_counted=r_squared.sqrt()<=r_cut
#             else:
#                 particles_counted=r_squared.bool()
#             attr_term=(sigma**6)/(r_squared**3)
#             rep_term=attr_term**2
#             v_pair=4*eps*(rep_term-attr_term)
#             # torch.where(condizione, valore_se_vera, valore_se_falsa)
#             V=V+torch.where(particles_counted, v_pair, torch.zeros_like(v_pair))
            
    
    
#     return V
            
def V_tail(n_particles, density, length_box_pbc, sigma, eps, *args, **kwargs):
    
    r_cut=length_box_pbc/2
    pot=(n_particles*8*torch.pi*eps*density*(sigma**6)*(sigma**6-3*(r_cut**6)))/(9*(r_cut**9))
    return pot
            
def distance(x):
    x=x.reshape(x.shape[0],-1,3)
    dr=x[:,0,:]-x[:,1,:]
    r_squared=torch.sum(dr**2, dim=1, keepdim=True)
    
    return r_squared.sqrt()




def Lennard_jones_potential(x, sigma, eps, pbc_cond=False, length_box_pbc=0.0 ,r_tilde=0.0, *args, **kwargs):
    
    L=length_box_pbc
    r_cut=length_box_pbc/2
    x=x.reshape(x.shape[0],-1,3)
    n_particles=x.shape[1]
    
    V = torch.zeros(
        (x.shape[0], 1),
        dtype=x.dtype,
        device=x.device
    )
    
    ij = torch.triu_indices(
        n_particles,
        n_particles,
        offset=1,
        device=x.device
    )
    i, j = ij[0], ij[1]

    # Differenze di posizione per tutte le coppie
    dr = x[:, i, :] - x[:, j, :]

    # Minimum-image convention
    if pbc_cond:
        dr = dr - L * torch.round(dr / L)

    # Distanze
    r_squared = torch.sum(dr**2, dim=-1)
    r = torch.sqrt(r_squared.clamp_min(1e-12))
    r=torch.where(r<r_tilde, r_tilde, r)
    if pbc_cond:
        particles_counted=r<=r_cut
    else:
        particles_counted=r.bool()
    
    attr_term=(sigma**6)/(r**6)
    rep_term=attr_term**2
    v_pair=4*eps*(rep_term-attr_term)
    # torch.where(condizione, valore_se_vera, valore_se_falsa)
    V=torch.where(particles_counted, v_pair, torch.zeros_like(v_pair)).sum(dim=1, keepdim=True)
    return V






def Coulomb_periodic_potential_simple(x, n_max, alpha, length_box_pbc=0.0, *args, **kwargs):
    
    L=length_box_pbc
    x=x.reshape(x.shape[0],-1,3)
    n_particles=x.shape[1]
    
    V = torch.zeros(
        (x.shape[0], 1),
        dtype=x.dtype,
        device=x.device
    )
    
    n_vect = [torch.tensor(v) for v in product(range(-n_max, n_max + 1), repeat=3)]
    n_vect=torch.stack((n_vect))
    # n_vect[int(n_vect.shape[0]/2),:]
    L_vect=(L*n_vect)
    k_vect=(2*torch.pi/L)*n_vect
    
    x_periodic=[x-L_vect[k,:] for k in range(n_vect.shape[0])]
    x_periodic=torch.stack(x_periodic)
    
    ij_upper = torch.triu_indices(
        n_particles,
        n_particles,
        offset=1,
        device=x.device
    )
    ij_lower = torch.tril_indices(
        n_particles,
        n_particles,
        offset=0,
        device=x.device
    )
    ij_different_cells=torch.cat([ij_upper, ij_lower], dim=1)
    i_different_cells, j_different_cells = ij_different_cells[0], ij_different_cells[1]
    i_same_cells, j_same_cells = ij_upper[0], ij_upper[1]
    V_real_part=0
    V_recipr_part=0
    
    
    for k in range(x_periodic.shape[0]):
        # print(f"{n_vect[k].numpy()}")
        if k==int(x_periodic.shape[0]/2):
            dr = x[:, i_same_cells, :] - x_periodic[k, :, j_same_cells, :]
        else:
            dr = x[:, i_different_cells, :] - x_periodic[k, :, j_different_cells, :]
        r_squared = torch.sum(dr**2, dim=-1)
        r = torch.sqrt(r_squared.clamp_min(1e-12))
        fact_real_part=torch.erfc(alpha*r)/r
        fact_real_part=torch.sum(fact_real_part, dim=-1, keepdim=True)
        if k!=int(x_periodic.shape[0]/2):
            fact_real_part=fact_real_part*0.5
        # print(f"fact_real_part: {fact_real_part.numpy()}")
        V_real_part+=fact_real_part
        
        if k!=int(x_periodic.shape[0]/2):
            k_vect_squared=k_vect[k,:]@k_vect[k,:]
            gauss_term_recipr=torch.exp(-k_vect_squared/(4*(alpha**2)))/k_vect_squared
            
            rho_k_single=torch.exp(-1j*(x@k_vect[k,:]))
            rho_k=torch.sum(rho_k_single, dim=-1, keepdim=True)
            rho_k_squared=torch.abs(rho_k)**2
            
            fact_recipr_part=(2*torch.pi/(L**3))*gauss_term_recipr*rho_k_squared
            # print(f"fact_recipr_part: {fact_recipr_part.numpy()}")
            V_recipr_part+=fact_recipr_part
    
    V_self_part=alpha*n_particles/torch.sqrt(torch.tensor(torch.pi))
    # print(f"V_self_part: {V_self_part.numpy()}")
    V_background_part=torch.pi*(n_particles**2)/(2*(alpha**2)*(L**3))
    # print(f"V_background_part: {V_background_part.numpy()}")

    V=V_real_part+V_recipr_part-V_self_part-V_background_part
    print("Coulomb_periodic_potential simple method")
    return V, V_real_part, V_recipr_part, V_self_part, V_background_part
    
    
def Coulomb_periodic_potential(x, n_max, alpha, length_box_pbc=0.0, *args, **kwargs):
    
    L=length_box_pbc
    x=x.reshape(x.shape[0],-1,3)
    n_particles=x.shape[1]
    
    V = torch.zeros(
        (x.shape[0], 1),
        dtype=x.dtype,
        device=x.device
    )
    
    n_vect = [torch.tensor(v) for v in product(range(-n_max, n_max + 1), repeat=3)]
    n_vect=torch.stack((n_vect))
    # n_vect[int(n_vect.shape[0]/2),:]
    L_vect=(L*n_vect)
    k_vect=(2*torch.pi/L)*n_vect
    pos_same_cell=int(n_vect.shape[0]/2)
    L_vect=torch.cat([L_vect[:pos_same_cell], L_vect[pos_same_cell+1:]])
    k_vect=torch.cat([k_vect[:pos_same_cell], k_vect[pos_same_cell+1:]])
    
    
    
    ij_upper = torch.triu_indices(
        n_particles,
        n_particles,
        offset=1,
        device=x.device
    )
    ij_lower = torch.tril_indices(
        n_particles,
        n_particles,
        offset=0,
        device=x.device
    )
    ij_different_cells=torch.cat([ij_upper, ij_lower], dim=1)
    i_different_cells, j_different_cells = ij_different_cells[0], ij_different_cells[1]
    i_same_cells, j_same_cells = ij_upper[0], ij_upper[1]
    V_real_part=0
    V_recipr_part=0
    
    
    x=x.unsqueeze(0)
    dr_same_cell=x[:,:,i_same_cells, :]-x[:,:,j_same_cells, :]
    r_squared = torch.sum(dr_same_cell**2, dim=-1)
    r = torch.sqrt(r_squared.clamp_min(1e-12))
    fact_real_part=torch.erfc(alpha*r)/r
    fact_real_part=torch.sum(fact_real_part, dim=-1, keepdim=True)
    V_real_part+=torch.sum(fact_real_part, dim=0)
    
    batch=10
    batch=min(L_vect.shape[0], batch)
    tot_loops=int(np.ceil(L_vect.shape[0]/batch))
    for k in range(tot_loops):
        start = k*batch
        end = min((k+1)*batch, L_vect.shape[0])
        
        L_vect_partial=L_vect[start:end,:]
        x_periodic=[x[0]-L_vect_partial[l,:] for l in range(L_vect_partial.shape[0])]
        x_periodic=torch.stack(x_periodic)
        
        dr=x[:,:,i_different_cells, :]-x_periodic[:,:,j_different_cells, :]
        r_squared = torch.sum(dr**2, dim=-1)
        r = torch.sqrt(r_squared.clamp_min(1e-12))
        fact_real_part=torch.erfc(alpha*r)/r
        fact_real_part=torch.sum(fact_real_part, dim=-1, keepdim=True)
        V_real_part+=0.5*torch.sum(fact_real_part, dim=0)
    
        k_vect_squared=torch.sum(k_vect[start:end,:]*k_vect[start:end,:], dim=1, keepdim=True)
        gauss_term_recipr=torch.exp(-k_vect_squared/(4*(alpha**2)))/k_vect_squared #[copies,1]
        gauss_term_recipr=gauss_term_recipr.unsqueeze(-1) #[copies,1,1]
        k_vect_unsqueezed=k_vect[start:end,:].unsqueeze(1).unsqueeze(1)
        rho_k_single=torch.exp(-1j*((x*k_vect_unsqueezed).sum(-1)))
        rho_k=torch.sum(rho_k_single, dim=-1, keepdim=True)
        rho_k_squared=torch.abs(rho_k)**2
        
        fact_recipr_part=gauss_term_recipr*rho_k_squared
        V_recipr_part+=(2*torch.pi/(L**3))*torch.sum(fact_recipr_part, dim=0)
    
    V_self_part=alpha*n_particles/torch.sqrt(torch.tensor(torch.pi))
    # print(f"V_self_part: {V_self_part.numpy()}")
    V_background_part=torch.pi*(n_particles**2)/(2*(alpha**2)*(L**3))
    # print(f"V_background_part: {V_background_part.numpy()}")

    V=V_real_part+V_recipr_part-V_self_part-V_background_part
    
    # print("Coulomb_periodic_potential vectorized method")
    # print(f"batch size used: {batch: d}")
    return V#, V_real_part, V_recipr_part, V_self_part, V_background_part
    
    
    
    
    
    
    
    
    
    
    