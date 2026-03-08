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
-- extend the length of the shock tube abit to ensure no reflections from the end wall

total_no_cells = 1e4
driver_cells = math.floor((cdrL + ddrL)/(cdrL + ddrL + stL) * total_no_cells)
print("Driver cells: ", driver_cells, " out of total: ", total_no_cells)
driven_cells = total_no_cells - driver_cells

quad_driver = CoonsPatch:new{p00=a0, p10=c0, p11=c1, p01=a1}
quad_driven = CoonsPatch:new{p00=c0, p10=d0, p11=d1, p01=c1}

grid_driver = StructuredGrid:new{psurface=quad_driver, niv=driver_cells+1, njv=3}
grid_driven = StructuredGrid:new{psurface=quad_driven, niv=driven_cells+1, njv=3}

-- ==== Profile reader + interpolator ====
local PROFILE_FILE = "postproc/driver_profile.csv"
local prof = {x={}, p={}, T={}, u={}}
local contact_x -- contact surface (m), read from 2nd numeric row, 5th column

-- Parse 5 numeric columns: x, p, T, u, contact
local function parse_numbers(line)
  -- allow commas/semicolons/whitespace as separators; accept scientific notation
  local x, p, T, u, c =
    line:match("([%+%-%.%deE]+)%s*[,;%s]+%s*([%+%-%.%deE]+)%s*[,;%s]+%s*([%+%-%.%deE]+)%s*[,;%s]+%s*([%+%-%.%deE]+)%s*[,;%s]+%s*([%+%-%.%deE]+)")
  if x then
    return tonumber(x), tonumber(p), tonumber(T), tonumber(u), tonumber(c)
  end
end

local function load_profile(filename)
  local fh = assert(io.open(filename, "r"), "Could not open profile file: "..filename)
  local numeric_row_count = 0
  for line in fh:lines() do
    local x, p, T, u, c = parse_numbers(line)
    if x then
      numeric_row_count = numeric_row_count + 1
      if numeric_row_count == 2 then
        contact_x = c  -- 2nd numeric row, 5th column
      end
      prof.x[#prof.x+1] = x
      prof.p[#prof.p+1] = p
      prof.T[#prof.T+1] = T
      prof.u[#prof.u+1] = u
    end
  end
  fh:close()

  assert(#prof.x >= 2, "Profile file must contain at least two numeric data rows.")
  assert(contact_x ~= nil, "Could not read contact surface (2nd numeric row, 5th column) from "..filename)

  -- sort by x and reorder arrays
  local idx = {}
  for i=1,#prof.x do idx[i] = i end
  table.sort(idx, function(a,b) return prof.x[a] < prof.x[b] end)
  local function reindex(arr)
    local out = {}
    for i=1,#idx do out[i] = arr[idx[i]] end
    return out
  end
  prof.x = reindex(prof.x); prof.p = reindex(prof.p)
  prof.T = reindex(prof.T); prof.u = reindex(prof.u)

  print(string.format("Loaded %d rows from %s. x-range=[%.6g,%.6g] m; contact_x=%.6g m",
        #prof.x, filename, prof.x[1], prof.x[#prof.x], contact_x))
end

-- Simple linear interpolator with clamping.
local function interp1(xs, ys, x)
   assert(type(xs)=="table" and type(ys)=="table" and #xs==#ys and #xs>=2, "interp1: bad arrays")
   if x <= xs[1] then return ys[1] end
   local n = #xs
   if x >= xs[n] then return ys[n] end
   local lo, hi = 1, n
   while hi - lo > 1 do
     local mid = math.floor((lo+hi)/2)
     if xs[mid] <= x then lo = mid else hi = mid end
   end
   local x0, x1 = xs[lo], xs[hi]
   local y0, y1 = ys[lo], ys[hi]
   local t = (x - x0)/(x1 - x0)
   return y0 + t*(y1 - y0)
 end

-- load once
load_profile(PROFILE_FILE)

-- ==== Initial-state functions ====
local driven_gas = FlowState:new{ p=20.0e3, T=300.0, massf = {driven=1.0}}

-- driver block: profile + composition split at contact_x
function driver_gas(x, y)
  local p = interp1(prof.x, prof.p, x)
  local T = interp1(prof.x, prof.T, x)
  local u = interp1(prof.x, prof.u, x)
  if (not p) or (not T) or p <= 0 or T <= 0 then
     error(string.format("Bad p/T at x=%.6g: p=%.6g T=%.6g", x, p or -1, T or -1))
     end
  if x < contact_x then
    -- upstream of contact: helium (ideal) fill
    print("u = ", u)
    return FlowState:new{ p=p, T=T, velx=u, vely=0.0, massf = {ideal=1.0} }  -- left of contact
  else
    -- downstream of contact: driver equilibrium mixture
    return FlowState:new{ p=p, T=T, velx=u, vely=0.0, massf = {driver=1.0} } -- right of contact
  end
end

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
    local name = "S" .. i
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

S26 = 10.804+cdrL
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
config.max_time = 6e-3  -- seconds
mpiDistributeBlocks{ntasks=8, dist="load-balance", preassign={[0]=1}}
config.max_step = 50000
config.cfl_value = 0.5
config.dt_plot = 10e-6
config.dt_history = 1e-6
config.dt_init = 1.0e-6


