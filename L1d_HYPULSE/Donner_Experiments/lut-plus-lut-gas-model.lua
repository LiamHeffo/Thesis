-- lut-plus-lut-gas-model.lua
-- Composite gas model using two uniform lookup tables.
-- Point 'driver_file' and 'driven_file' at Lua files that configure a UniformLUT each.
-- Example driver/driven files should each define a 'UniformLUT = { ... }' table.
model = "UniformLUTPlusUniformLUTGas"

UniformLUTPlusUniformLUTGas = {
  driver_file = "lut-ethylene_oxygen.lua",  -- <-- you provide this
  driven_file = "cea-lut-air-version-test.lua",  -- <-- you provide this
}

-- Example usage in a top-level gas model loader:
-- dofile("lut-plus-lut-gas-model.lua")
-- setGasModel('uniform_lut_plus_uniform_lut')  -- or as appropriate in your build
