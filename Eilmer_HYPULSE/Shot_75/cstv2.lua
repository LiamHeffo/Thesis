-- cstv2.lua  (three-block layout split at the contact surface)
config.title = "High-performance shock tube with profile-driven driver (3-block split)."
print(config.title)

config.dimensions   = 2
config.axisymmetric = true
config.n_scalars    = 1  -- one mass fraction scalar

-- ==== Gas models (keep your original) ====
-- nsp, nmodes, gm = setGasModel('lut-plus-lut-gas-model.lua')
nsp, nmodes, gm = setGasModel('lut-plus-lut-plus-ideal-gas-model.lua')

-- ==== Fill Conditions =====
p1 = 20e3 --Pa
T1 = 300 --K

-- ==== Geometry ====
cdrL = 2.44    -- driver length (m)
ddrL = 10.177  -- distance from driver to detonation diaphragm (m)
stL  = 12.068  -- driven tube length (m)
R    = 0.1     -- tube radius (m)

-- Key x-locations (along centreline)
local x0_left      = 0.0
local x_deton_diap = cdrL + ddrL
local x_end        = x_deton_diap + stL + 2.0  -- extend to avoid end-wall reflections

-- Corner points (bottom 0, top 1)
local a0 = {x=x0_left,      y=0.0};  local a1 = {x=x0_left,      y=R}
local c0 = {x=x_deton_diap, y=0.0};  local c1 = {x=x_deton_diap, y=R}
local d0 = {x=x_end,        y=0.0};  local d1 = {x=x_end,        y=R}

-- ==== Profile reader + interpolator ====
local PROFILE_FILE = "postproc/driver_profile.csv"
local prof = {x={}, p={}, T={}, velx={}}
local contact_x   -- contact surface (m), read from 2nd numeric row, 5th column

-- Parse 5 numeric columns: x, p, T, velx, contact
local function parse_numbers(line)
  local x, p, T, velx, c =
    line:match("([%+%-%.%deE]+)%s*[,;%s]+%s*([%+%-%.%deE]+)%s*[,;%s]+%s*([%+%-%.%deE]+)%s*[,;%s]+%s*([%+%-%.%deE]+)%s*[,;%s]+%s*([%+%-%.%deE]+)")
  if x then return tonumber(x), tonumber(p), tonumber(T), tonumber(velx), tonumber(c) end
end

local function load_profile(filename)
  local fh = assert(io.open(filename, "r"), "Could not open profile file: "..filename)
  local numeric_row_count = 0
  for line in fh:lines() do
    local x, p, T, velx, c = parse_numbers(line)
    if x then
      numeric_row_count = numeric_row_count + 1
      if numeric_row_count == 2 then contact_x = c end  -- 2nd numeric row, 5th column
      prof.x[#prof.x+1] = x; prof.p[#prof.p+1] = p; prof.T[#prof.T+1] = T; prof.velx[#prof.velx+1] = velx
    end
  end
  fh:close()

  assert(#prof.x >= 2, "Profile file must contain at least two numeric data rows.")
  assert(contact_x,    "Could not read contact surface (2nd numeric row, 5th column).")

  -- sort by x (just in case)
  local idx = {}; for i=1,#prof.x do idx[i]=i end
  table.sort(idx, function(a,b) return prof.x[a] < prof.x[b] end)
  local function reindex(arr) local out={}; for i=1,#idx do out[i]=arr[idx[i]] end; return out end
  prof.x = reindex(prof.x); prof.p = reindex(prof.p); prof.T = reindex(prof.T); prof.velx = reindex(prof.velx)

  print(string.format("Loaded %d rows from %s. x-range=[%.6g, %.6g] m; contact_x=%.6g m",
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

-- load profile once to get contact_x etc.
load_profile(PROFILE_FILE)

-- Sanity & clamping for contact_x
do
  local xmin, xmax = x0_left, x_deton_diap
  if contact_x < xmin then
    print(string.format("[warn] contact_x=%.6g < driver-left; clamping to %.6g", contact_x, xmin))
    contact_x = xmin + 1e-9
  elseif contact_x > xmax then
    print(string.format("[warn] contact_x=%.6g > diaphragm; clamping to %.6g", contact_x, xmax))
    contact_x = xmax - 1e-9
  end
end

-- ==== Initial-state functions (two profile-driven functions for the driver) ====
-- Left of contact: helium (ideal)
local function gas_left_of_contact(x, y)
  local p = interp1(prof.x, prof.p, x)
  local T = interp1(prof.x, prof.T, x)
  local velx = interp1(prof.x, prof.velx, x)
  if (not p) or (not T) or p<=0 or T<=0 then
    error(string.format("gas_left_of_contact: bad p/T at x=%.6g (p=%.6g, T=%.6g)", x, p or -1, T or -1))
  end
  return FlowState:new{ p=p, T=T, velx=velx, vely=0.0, massf = {ideal=1.0}}  -- helium side
end

-- Right of contact (up to detonation diaphragm): detonation products (driver mix)
local function gas_right_of_contact(x, y)
  local p = interp1(prof.x, prof.p, x)
  local T = interp1(prof.x, prof.T, x)
  local velx = interp1(prof.x, prof.velx, x)
  if (not p) or (not T) or p<=0 or T<=0 then
    error(string.format("gas_right_of_contact: bad p/T at x=%.6g (p=%.6g, T=%.6g)", x, p or -1, T or -1))
  end
  return FlowState:new{ p=p, T=T, velx=velx, vely=0.0, massf = {driver=1.0}}  -- detonation products side
end

-- Driven block:
local driven_gas = FlowState:new{ p=p1, T=T1, massf = {driven=1.0}}

-- ==== Three-block grid build ====
-- Split driver into two Coons patches at contact_x
local h0 = {x=contact_x, y=0.0}
local h1 = {x=contact_x, y=R}

local quad_helium   = CoonsPatch:new{ p00=a0, p10=h0, p11=h1, p01=a1 }  -- [0, contact_x]
local quad_deto     = CoonsPatch:new{ p00=h0, p10=c0, p11=c1, p01=h1 }  -- [contact_x, diaphragm]
local quad_driven   = CoonsPatch:new{ p00=c0, p10=d0, p11=d1, p01=c1 }  -- [diaphragm, end]

-- Cell allocation
local total_no_cells = 2e3
local driver_cells   = math.floor((x_deton_diap - x0_left) / (x_end - x0_left) * total_no_cells)
local driven_cells   = total_no_cells - driver_cells

local driver_len     = (x_deton_diap - x0_left)
local helium_len     = (contact_x - x0_left)
local deto_len       = (x_deton_diap - contact_x)

local helium_cells   = math.max(2, math.floor(driver_cells * helium_len/driver_len + 0.5))
local deto_cells     = math.max(2, driver_cells - helium_cells)

-- Guard against pathological splits
if deto_cells < 2 then
  deto_cells   = 2
  helium_cells = math.max(2, driver_cells - deto_cells)
end

print(string.format("Cell budget (total=%d): helium=%d, detonation=%d, driven=%d",
  total_no_cells, helium_cells, deto_cells, driven_cells))

local grid_helium = StructuredGrid:new{ psurface=quad_helium, niv=helium_cells+1, njv=3 }
local grid_deto   = StructuredGrid:new{ psurface=quad_deto,   niv=deto_cells+1,   njv=3 }
local grid_driven = StructuredGrid:new{ psurface=quad_driven, niv=driven_cells+1, njv=3 }

-- ==== Blocks ====
-- Helium block (left of contact)
blk_helium = FluidBlock:new{ grid=grid_helium, initialState=gas_left_of_contact }
-- Detonation-products block (right of contact to diaphragm)
blk_deto   = FluidBlock:new{ grid=grid_deto, initialState=gas_right_of_contact }
-- Driven block (downstream of diaphragm)
blk_driven = FluidBlock:new{ grid=grid_driven, initialState=driven_gas }

identifyBlockConnections()

-- ==== History points ====
function make_history_points(args)
  local dx           = assert(args.dx, "dx is required")
  local start_sensor = assert(args.start_sensor, "start_sensor is required")
  local end_sensor   = assert(args.end_sensor, "end_sensor is required")
  local x            = assert(args.x0, "x0 (starting x) is required")
  local y            = args.y or 0.025

  for i = start_sensor, end_sensor do
    local name = "loc" .. i
    _G[name] = x
    setHistoryPoint{ x = x, y = y }
    x = x + dx
  end
end

dx = 0.5  -- spacing for history points
make_history_points{
  x0 = x_deton_diap, y = 0.025, dx = dx,
  start_sensor = 0, end_sensor = math.floor(stL/dx)
}

-- Manually add sensors S26 to S31 at exact positions (relative to x=0 reference)
S26 = 10.804 + cdrL
S27 = S26 + 2.210
S28 = S27 + 2.286
S29 = S28 + 2.286
S30 = S29 + 2.286
S31 = S30 + 1.295

setHistoryPoint{ x = S26, y = 0.025 }
setHistoryPoint{ x = S27, y = 0.025 }
setHistoryPoint{ x = S28, y = 0.025 }
setHistoryPoint{ x = S29, y = 0.025 }
setHistoryPoint{ x = S30, y = 0.025 }
setHistoryPoint{ x = S31, y = 0.025 }

-- ==== Time marching ====
config.max_time   = 6e-3
config.max_step   = 100000
config.cfl_value  = 0.5
config.dt_plot    = 10e-6
config.dt_history = 1e-6
config.dt_init    = 1.0e-6
