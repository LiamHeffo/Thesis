-- cea-556-n2-296-h2-148-o2-gas-model.lua

-- This is me re-creating some of the HYPULSE detonation driver compositions

-- This composition is from Shot 76 GASL Records

-- I got the required species from 
-- Jachimowski (1988) An Analytical Study of the Hydrogen-Air Reaction
-- Mechanism With Application to Scramjet Combustion
--  Liam Heffernan (liam.heffernan@uqconnect.edu.au) (13/01/24)

model = "CEAGas"

CEAGas = {
  mixtureName = 'cea-556-n2-296-h2-148-o2',
  speciesList = {"H2","O2","N2"},
  reactants = {H2=0.296, O2=0.148, N2 = 0.556},
  inputUnits = "moles",
  withIons = false,
  trace = 1.0e-10
}
