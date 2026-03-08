-- cst.lua  (augmented to read driver_profile.csv)
config.title = "High-performance shock tube with profile-driven driver."
print(config.title)

config.dimensions = 2
config.axisymmetric = true

-- ==== Gas models (keep your original) ====
nsp, nmodes, gm = setGasModel('lut-plus-lut-gas-model.lua')
print("GasModel nsp= ", nsp, " nmodes= ", nmodes, " gm= ", gm)

-- Uniform driven (air) baseline; driver will be set via function
local driven_gas  = FlowState:new{p=5.0e3, T=300.0, massf={driven=1.0}}

-- ==== Geometry ====
drL = 0.5; stL = 6  -- driver length, shock tube length
R = 0.1
a0 = {x=0.0,  y=0.0}; a1 = {x=0.0,  y=R}
b0 = {x=drL,  y=0.0}; b1 = {x=drL,  y=R}
c0 = {x=drL+stL, y=0.0}; c1 = {x=drL+stL, y=R}

total_no_cells = 2e3
driver_cells = math.floor(drL/(drL + stL) * total_no_cells)
print("Driver cells: ", driver_cells, " out of total: ", total_no_cells)
driven_cells = total_no_cells - driver_cells

quad_driver = CoonsPatch:new{p00=a0, p10=b0, p11=b1, p01=a1}
quad_driven = CoonsPatch:new{p00=b0, p10=c0, p11=c1, p01=b1}

grid_driver = StructuredGrid:new{psurface=quad_driver, niv=driver_cells+1, njv=3}
grid_driven = StructuredGrid:new{psurface=quad_driven, niv=driven_cells+1, njv=3}

-- ==== Profile reader + interpolator ====
local PROFILE_FILE = "driver_profile.csv"  

local prof = {x={}, p={}, T={}, u={}}

local function parse_numbers(line)
   -- matches 4 floating numbers separated by commas or whitespace
   local x, p, T, u = line:match("([%+%-%.%deE]+)%s*[,;%s]%s*([%+%-%.%deE]+)%s*[,;%s]%s*([%+%-%.%deE]+)%s*[,;%s]%s*([%+%-%.%deE]+)")
   if x then return tonumber(x), tonumber(p), tonumber(T), tonumber(u) end
end

local function load_profile(filename)
   local fh = io.open(filename, "r")
   if not fh then
      error("Could not open profile file: "..filename)
   end
   for line in fh:lines() do
      if #line > 0 and line:sub(1,1) ~= "#" then
         local x,p,T,u = parse_numbers(line)
         if x then
            table.insert(prof.x, x); table.insert(prof.p, p)
            table.insert(prof.T, T); table.insert(prof.u, u)
         end
      end
   end
   fh:close()
   assert(#prof.x >= 2, "Profile file must contain at least two data rows.")

   -- sort by x (just in case)
   local idx = {}
   for i=1,#prof.x do idx[i] = i end
   table.sort(idx, function(a,b) return prof.x[a] < prof.x[b] end)
   local function reindex(arr)
      local out = {}
      for i=1,#idx do out[i] = arr[idx[i]] end
      return out
   end
   prof.x = reindex(prof.x)
   prof.p = reindex(prof.p)
   prof.T = reindex(prof.T)
   prof.u = reindex(prof.u)

   print(string.format("Loaded %d rows from %s. x-range = [%.6g, %.6g] m",
         #prof.x, filename, prof.x[1], prof.x[#prof.x]))
end

local function interp1(xarr, yarr, xq)
   -- clamp
   if xq <= xarr[1] then return yarr[1] end
   local n = #xarr
   if xq >= xarr[n] then return yarr[n] end
   -- binary search for bracketing interval
   local iL, iR = 1, n
   while (iR - iL) > 1 do
      local mid = math.floor(0.5 * (iL + iR))
      if xarr[mid] <= xq then iL = mid else iR = mid end
   end
   local xL, xR = xarr[iL], xarr[iR]
   local yL, yR = yarr[iL], yarr[iR]
   local t = (xq - xL) / (xR - xL)
   return yL + t * (yR - yL)
end

-- Load the profile once at startup
load_profile(PROFILE_FILE)

-- ==== Initial-state functions ====
function driver_gas(x, y)
   local p = interp1(prof.x, prof.p, x)
   local T = interp1(prof.x, prof.T, x)
   local u = interp1(prof.x, prof.u, x)
   return FlowState:new{p=p, T=T, velx=u, vely=0.0, massf={driver=1.0}}
end

-- ==== Blocks ====
-- Driver block
blk_driver = FBArray:new{grid=grid_driver, nib=2, initialState=driver_gas}
-- Driven block
blk_driven = FBArray:new{grid=grid_driven, nib=6, initialState=driven_gas}
identifyBlockConnections()

-- Creates globals S<idx> (e.g., S26) and calls setHistoryPoint for each.
-- Usage example:
--   make_history_points{ x0 = 0.5, y = 0.05, dx = 0.1, start_sensor = 26, end_sensor = 66 }

function make_history_points(args)
  local dx           = assert(args.dx, "dx is required")
  local start_sensor = assert(args.start_sensor, "start_sensor is required")
  local end_sensor   = assert(args.end_sensor, "end_sensor is required")
  local x            = assert(args.x0, "x0 (starting x) is required")
  local y            = args.y or 0.05

  for i = start_sensor, end_sensor do
    local name = "S" .. i
    _G[name] = x                  -- define S26, S27, ... as globals
    setHistoryPoint{ x = x, y = y }
    x = x + dx
  end
end

make_history_points{ x0 = drL, y = 0.05, dx = 0.1, start_sensor = 26, end_sensor = 66 }

-- ==== Time marching (keep/tune as needed) ====
config.max_time = 3.5e-3  -- seconds
mpiDistributeBlocks{ntasks=8, dist="load-balance", preassign={[0]=1}}
config.max_step = 50000
config.cfl_value = 0.5
config.dt_plot = 10e-6
config.dt_history = 1e-6
config.dt_init = 1.0e-6


