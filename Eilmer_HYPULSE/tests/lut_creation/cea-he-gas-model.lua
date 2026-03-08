-- Ar with ions CEA backed gas model
-- I got the species list from intuition and various old PITOT runs with this composition.
-- Chris James (c.james4@uq.edu.au) - 12/06/21

model = "CEAGas"

CEAGas = {
  mixtureName = 'he',
  speciesList = {'He'},
  reactants = {He=1.0},
  inputUnits = "moles",
  withIons = false,
  trace = 1.0e-6
}
