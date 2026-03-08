-- cst.lua  (augmented to read driver_profile.csv)
config.title = "High-performance shock tube with profile-driven driver."
print(config.title)

config.dimensions = 2
config.axisymmetric = true
config.n_scalars    = 1  -- one mass fraction scalar


-- ==== Gas models (keep your original) ====
nsp, nmodes, gm = setGasModel('lut-plus-lut-plus-ideal-gas-model.lua')
-- nsp, nmodes, gm = setGasModel('lut-plus-lut-gas-model.lua')


print("GasModel nsp= ", nsp, " nmodes= ", nmodes, " gm= ", gm)
cdrL = 10; ddrL = 10; stL = 10  -- driver length, shock tube leng
-- ==== Geometry ====
R = 0.1
a0 = {x=0.0,  y=0.0}; a1 = {x=0.0,  y=R}
b0 = {x=cdrL, y=0.0}; b1 = {x=cdrL, y=R}
c0 = {x=ddrL + cdrL,  y=0.0}; c1 = {x=ddrL + cdrL,  y=R}
d0 = {x=ddrL+stL +cdrL, y=0.0}; d1 = {x=ddrL+stL + cdrL, y=R}

total_no_cells = 5000
ideal_cells = math.floor( 0.33 * total_no_cells)
driver_cells = math.floor( 0.33 * total_no_cells)
driven_cells = total_no_cells - driver_cells - ideal_cells
print("\nIdeal cells: ", ideal_cells, " out of total: ", total_no_cells)
print("Driver cells: ", driver_cells, " out of total: ", total_no_cells)
print("Driven cells: ", driven_cells, " out of total: ", total_no_cells)
print("\n")

quad_ideal = CoonsPatch:new{p00=a0, p10=b0, p11=b1, p01=a1}
quad_driver = CoonsPatch:new{p00=b0, p10=c0, p11=c1, p01=b1}
quad_driven = CoonsPatch:new{p00=c0, p10=d0, p11=d1, p01=c1}

grid_ideal = StructuredGrid:new{psurface=quad_ideal, niv=ideal_cells+1, njv=3}
grid_driver = StructuredGrid:new{psurface=quad_driver, niv=driver_cells+1, njv=3}
grid_driven = StructuredGrid:new{psurface=quad_driven, niv=driven_cells+1, njv=3}

-- ==== Initial-state functions ====
ideal_gas = FlowState:new{ p=2e5, T=200, velx=0, vely=0, massf = {ideal=1.0} }
driver_gas = FlowState:new{ p=2e6, T=4000, velx=400, vely=0.0, massf = {driver=1.0} }  
driven_gas = FlowState:new{ p=20e3, T=300.0, massf = {driven=1.0}}

print("Ideal gas: ", ideal_gas); 
print("Driver gas: ", driver_gas);
print("Driven gas: ", driven_gas); 


-- ==== Blocks ====
-- Driver block
blk_ideal = FluidBlock:new{grid=grid_ideal, initialState=ideal_gas}
blk_driver = FluidBlock:new{grid=grid_driver, initialState=driver_gas}
blk_driven = FluidBlock:new{grid=grid_driven, initialState=driven_gas}
identifyBlockConnections()

-- ==== Time marching (keep/tune as needed) ====
config.max_step = 1000
config.cfl_value = 0.5
config.dt_plot = 10e-6
config.dt_history = 1e-6
config.dt_init = 1.0e-6


