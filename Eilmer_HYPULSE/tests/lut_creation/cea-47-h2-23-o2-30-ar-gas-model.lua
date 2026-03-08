-- cea-267-h2-133-o2-60-ar-gas-model.lua
-- This is me re-creating some of the HYPULSE detonation driver compositions
-- for Liam Heffernan. 
-- This composition is from Table 3 for the M8 conditions in the HYPULSE
-- chapter of Lu and Marren's Advanced Hypersonic Test Facilities textbook:
-- Chue et al. Chapter 3: NASA's HYPULSE Facility at GASL - A Dual Mode,
-- Dual Driver Reflected-Shock/Expansion Tunnel
-- I got the required species from 
-- Jachimowski (1988) An Analytical Study of the Hydrogen-Air Reaction
-- Mechanism With Application to Scramjet Combustion
--  Chris James (c.james4@uq.edu.au) 25/08/23

model = "CEAGas"

CEAGas = {
  mixtureName = 'cea-30-h2-47-o2-23-ar',
  speciesList = {"H2", "H", "O2", "O", "OH", "H2O", "H2O2", "HO2", "Ar"},
  reactants = {H2=0.470, O2=0.230, Ar = 0.3},
  inputUnits = "moles",
  withIons = false,
  trace = 1.0e-10
}
