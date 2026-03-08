-- cea-ethylene-oxygen.lua


model = "CEAGas"

CEAGas = {
  mixtureName = 'cea-ethylene-oxygen',
  speciesList = {"CO", "CO2", "H20", "O2", "OH", "O", "H2", "H", "HO2", "H202", "HCO"},
  reactants = {O2=0.25, C2H2=0.75},
  inputUnits = "moles",
  withIons = false,
  trace = 1.0e-10
}
