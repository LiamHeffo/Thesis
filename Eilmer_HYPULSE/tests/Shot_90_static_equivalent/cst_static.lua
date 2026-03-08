-- cst.lua  (augmented to read driver_profile.csv)
config.title = "High-performance shock tube with profile-driven driver."
print(config.title)

config.dimensions = 2
config.axisymmetric = true

-- ==== Gas models (keep your original) ====
-- nsp, nmodes, gm = setGasModel('lut-plus-lut-gas-model.lua')
nsp, nmodes, gm = setGasModel('lut-plus-lut-plus-ideal-gas-model.lua')

-- print("GasModel nsp= ", nsp, " nmodes= ", nmodes, " gm= ", gm)

-- ==== Geometry ====
cdrL = 2.44; ddrL = 10.177; stL = 12.068  -- driver length, shock tube length
R = 0.1
a0 = {x=0.0,  y=0.0}; a1 = {x=0.0,  y=R}
b0 = {x=cdrL, y=0.0}; b1 = {x=cdrL, y=R}
c0 = {x=ddrL + cdrL,  y=0.0}; c1 = {x=ddrL + cdrL,  y=R}
d0 = {x=ddrL+stL +cdrL + 2, y=0.0}; d1 = {x=ddrL+stL + cdrL + 2, y=R}

total_no_cells = 2e3
driver_cells = math.floor((cdrL + ddrL)/(cdrL + ddrL + stL) * total_no_cells)
print("Driver cells: ", driver_cells, " out of total: ", total_no_cells)
driven_cells = total_no_cells - driver_cells

quad_driver = CoonsPatch:new{p00=a0, p10=c0, p11=c1, p01=a1}
quad_driven = CoonsPatch:new{p00=c0, p10=d0, p11=d1, p01=c1}

grid_driver = StructuredGrid:new{psurface=quad_driver, niv=driver_cells+1, njv=3}
grid_driven = StructuredGrid:new{psurface=quad_driven, niv=driven_cells+1, njv=3}

driven_gas = FlowState:new{ p=20.0e3, T=300.0, massf = {driven=1.0}}
driver_gas = FlowState:new{ p=19.74e6, T=3956, velx=0.0, vely=0.0, massf = {driver=1.0} } 

-- ==== Blocks ====
-- Driver block
blk_driver = FBArray:new{grid=grid_driver, nib=4, initialState=driver_gas}
-- Driven block
blk_driven = FBArray:new{grid=grid_driven, nib=4, initialState=driven_gas}
identifyBlockConnections()

-- Creates globals S<idx> (e.g., S26) and calls setHistoryPoint for each.
-- Usage example:
--   make_history_points{ x0 = 0.5, y = 0.05, dx = 0.1, start_sensor = 26, end_sensor = 66 }

function make_history_points(args)
  local dx           = assert(args.dx, "dx is required")
  local start_sensor = assert(args.start_sensor, "start_sensor is required")
  local end_sensor   = assert(args.end_sensor, "end_sensor is required")
  local x            = assert(args.x0, "x0 (starting x) is required")
  local y            = args.y or 0.025

  for i = start_sensor, end_sensor do
    local name = "loc" .. i
    _G[name] = x                  -- define S26, S27, ... as globals
    setHistoryPoint{ x = x, y = y }
    x = x + dx
  end
end

--- ==== History points ====

dx = 0.5  -- spacing for history points

make_history_points{ x0 = ddrL + cdrL, y = 0.025, dx = dx, start_sensor = 0, end_sensor = math.floor(stL/dx) }

--- Manually add sensors S26 to S31 at their exact positions
-- (to match experimental sensor positions)
-- Positions from "HYPULSE Shock Tube Sensor Positions" document

S26 = ddrL+cdrL+0.5
S27 = S26+2.210
S28 = S27+2.286
S29 = S28+2.286
S30 = S29+2.286
S31 = S30+1.295

setHistoryPoint{ x = S26, y = 0.025 }
setHistoryPoint{ x = S27, y = 0.025 }
setHistoryPoint{ x = S28, y = 0.025 }
setHistoryPoint{ x = S29, y = 0.025 }
setHistoryPoint{ x = S30, y = 0.025 }
setHistoryPoint{ x = S31, y = 0.025 }

-- ==== Time marching ====
config.max_time = 2e-3  -- seconds
mpiDistributeBlocks{ntasks=8, dist="load-balance", preassign={[0]=1}}
config.max_step = 50000
config.cfl_value = 0.5
config.dt_plot = 10e-6
config.dt_history = 1e-6
config.dt_init = 1.0e-6


