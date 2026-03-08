-- lut-plus-lut-plus-ideal-gas-model.lua
-- Composite gas model using two uniform lookup tables and an ideal gas.
-- Point 'driver_file' and 'driven_file' at Lua files that configure a UniformLUT each.
-- Example driver/driven files should each define a 'UniformLUT = { ... }' table.
model = "UniformLUTPlusUniformLUTPlusIdealGas"

UniformLUTPlusUniformLUTPlusIdealGas = {
  driver_file = "lut-30-ar-high-temp.lua",
  driven_file = "cea-lut-air-version-test.lua",
  ideal_file  = "ideal-helium-gas-model.lua",
}

