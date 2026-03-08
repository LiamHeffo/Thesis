-- cst.lua
-- High-performance shock tube with helium driving air
-- in a constant-diameter tube.  The temperatures in the air
-- are high enough to induce strong thermochemical effects.
--
-- Adapted/ported from 3D/sod-shock-tube and eilmer3 classic shock tube.
-- PJ 2019-07-15

config.title = "High-performance shock tube with helium driving air."
print(config.title)

nsp, nmodes = setGasModel('lut-plus-helium-gas-model.lua')
print("GasModel nsp= ", nsp, " nmodes= ", nmodes)
helium = FlowState:new{p=34.0e6, T=300, massf={ideal=1.0}}
air = FlowState:new{p=700.0e3, T=300.0, massf={lut=1.0}}

L = 2.5; R = 0.1; diaphragm=0.5
a0 = {x=0.0, y=0.0}; a1 = {x=0.0, y=R}
b0 = {x=diaphragm, y=0.0}; b1 = {x=diaphragm, y=R}
c0 = {x=L, y=0.0}; c1 = {x=L, y=R}
quad_driver = CoonsPatch:new{p00=a0, p10=b0, p11=b1, p01=a1}
quad_driven = CoonsPatch:new{p00=b0, p10=c0, p11=c1, p01=b1}

grid_driver = StructuredGrid:new{psurface=quad_driver, niv=1201, njv=4}
grid_driven = StructuredGrid:new{psurface=quad_driven, niv=1201, njv=4}

blk_driver = FluidBlock:new{grid=grid_driver, initialState=helium}
blk_driven = FluidBlock:new{grid=grid_driven, initialState=air}
identifyBlockConnections()

setHistoryPoint{x = 0.05, y = R}

config.max_time = 1.7e-3  -- seconds (0.7ms)
config.max_step = 20000
config.dt_plot = 1e-6
config.dt_history = 1e-6

-- Daryl's experiment with Lachlan's low-dissipation flux calculator
-- uses 3 ghost-cells and so requires njv=4 in the grids (above).
-- config.flux_calculator = 'adaptive_ausmdv_asf'
