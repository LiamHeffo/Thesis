-- cstv2.lua  (three-block layout split at the contact surface)
config.title = "Shot 82 - ZND Test."
print(config.title)
config.dimensions   = 2
config.axisymmetric = true

-- ==== Time marching ====
config.max_time   = 3e-5
config.max_step   = 100000
config.cfl_value  = 0.8
config.dt_plot    = 1e-7
config.dt_history = 1e-7

-- ==== Gas models (keep your original) ====
nsp, nmodes, gm = setGasModel('lut-plus-lut-plus-ideal-gas-model.lua')

-- ==== Fill Conditions =====
p1 = 20.1e3 --Pa
T1 = 300 --K

-- ==== Geometry ====
cdrL = 0.995    -- driver length (m)
ddrL = 0.005  -- distance from driver to detonation diaphragm (m)
stL1  = 0.05 -- driven tube length (m)
R    = 0.1     -- tube radius (m)














-- Key x-locations (along centreline)
local x0_left      = 0.0
local x_deton_diap = cdrL + ddrL
local x_end        = x_deton_diap + stL1  -- extend to avoid end-wall reflections

-- Corner points (bottom 0, top 1)
local a0 = {x=x0_left,      y=0.0};  local a1 = {x=x0_left,      y=R}
local c0 = {x=x_deton_diap, y=0.0};  local c1 = {x=x_deton_diap, y=R}
local d0 = {x=x_deton_diap+0.005,        y=0.0};  local d1 = {x=x_deton_diap+0.005,        y=R}
local e0 = {x=x_deton_diap+0.01,        y=0.0};  local e1 = {x=x_deton_diap+0.01,        y=R}
local f0 = {x=x_deton_diap+0.015,        y=0.0};  local f1 = {x=x_deton_diap+0.015,        y=R}
local g0 = {x=x_deton_diap+0.02,        y=0.0};  local g1 = {x=x_deton_diap+0.02,        y=R}
local h0 = {x=x_deton_diap+0.025,        y=0.0};  local h1 = {x=x_deton_diap+0.025,        y=R}
local i0 = {x=x_deton_diap+0.03,        y=0.0};  local i1 = {x=x_deton_diap+0.03,        y=R}
local j0 = {x=x_deton_diap+0.035,        y=0.0};  local j1 = {x=x_deton_diap+0.035,        y=R}
local k0 = {x=x_deton_diap+0.04,        y=0.0};  local k1 = {x=x_deton_diap+0.04,        y=R}
local l0 = {x=x_deton_diap+0.045,        y=0.0};  local l1 = {x=x_deton_diap+0.045,        y=R}
local m0 = {x=x_end,        y=0.0};  local m1 = {x=x_end,        y=R}


-- ==== Profile reader + interpolator ====
local PROFILE_FILE = "driver_profile.csv"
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
-- do
--   local xmin, xmax = x0_left, x_deton_diap
--   if contact_x < xmin then
--     print(string.format("[warn] contact_x=%.6g < driver-left; clamping to %.6g", contact_x, xmin))
--     contact_x = xmin + 1e-9
--   elseif contact_x > xmax then
--     print(string.format("[warn] contact_x=%.6g > diaphragm; clamping to %.6g", contact_x, xmax))
--     contact_x = xmax - 1e-9
--   end
-- end

-- ==== Initial-state functions (two profile-driven functions for the driver) ====
-- Left of contact: helium (ideal)
local function gas_left_of_contact(x, y)
  local p = interp1(prof.x, prof.p, x)
  local T = interp1(prof.x, prof.T, x)
  local velx = interp1(prof.x, prof.velx, x)
  if (not p) or (not T) or p<=0 or T<=0 then
    error(string.format("gas_left_of_contact: bad p/T at x=%.6g (p=%.6g, T=%.6g)", x, p or -1, T or -1))
  end
  return FlowState:new{ p=p, T=T, velx=velx, vely=0.0, massf = {driver=1.0}}  -- helium side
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
local b0 = {x=contact_x, y=0.0}
local b1 = {x=contact_x, y=R}

local quad_helium   = CoonsPatch:new{ p00=a0, p10=b0, p11=b1, p01=a1 }  -- [0, contact_x]
local quad_deto     = CoonsPatch:new{ p00=b0, p10=c0, p11=c1, p01=b1 }  -- [contact_x, diaphragm]

local quad_driven1   = CoonsPatch:new{ p00=c0, p10=d0, p11=d1, p01=c1 }  
local quad_driven2   = CoonsPatch:new{ p00=d0, p10=e0, p11=e1, p01=d1 }  
local quad_driven3   = CoonsPatch:new{ p00=e0, p10=f0, p11=f1, p01=e1 }  
local quad_driven4   = CoonsPatch:new{ p00=f0, p10=g0, p11=g1, p01=f1 }  
local quad_driven5   = CoonsPatch:new{ p00=g0, p10=h0, p11=h1, p01=g1 }  
local quad_driven6   = CoonsPatch:new{ p00=h0, p10=i0, p11=i1, p01=h1 }  
local quad_driven7   = CoonsPatch:new{ p00=i0, p10=j0, p11=j1, p01=i1 }  
local quad_driven8   = CoonsPatch:new{ p00=j0, p10=k0, p11=k1, p01=j1 }  
local quad_driven9   = CoonsPatch:new{ p00=k0, p10=l0, p11=l1, p01=k1 }  
local quad_driven10  = CoonsPatch:new{ p00=l0, p10=m0, p11=m1, p01=l1 }  

-- Grid resolution (cells in i-direction)
-- Aim for about 5000 cells in the driven section

local driven_cells   = 5000
local helium_cells   = 500
local deto_cells     = 2000

helium_cell_size = cdrL / helium_cells * 1000
detonation_cell_size = ddrL / deto_cells * 1000
driven_cell_size = stL1 / driven_cells * 1000

print(string.format("Helium cell size: %.2f", helium_cell_size))
print(string.format("Detonation cell size: %.6f mm", detonation_cell_size))
print(string.format("Driven cell size: %.6f mm", driven_cell_size))

print(string.format("Cell budget: helium=%d, detonation=%d, driven=%d",
 helium_cells, deto_cells, driven_cells))

local grid_helium = StructuredGrid:new{ psurface=quad_helium, niv=helium_cells+1, njv=3 }
local grid_deto   = StructuredGrid:new{ psurface=quad_deto,   niv=deto_cells+1,   njv=3 }

local grid_driven1 = StructuredGrid:new{ psurface=quad_driven1, niv=driven_cells/10+1, njv=3 }
local grid_driven2 = StructuredGrid:new{ psurface=quad_driven2, niv=driven_cells/10+1, njv=3 }
local grid_driven3 = StructuredGrid:new{ psurface=quad_driven3, niv=driven_cells/10+1, njv=3 }
local grid_driven4 = StructuredGrid:new{ psurface=quad_driven4, niv=driven_cells/10+1, njv=3 }
local grid_driven5 = StructuredGrid:new{ psurface=quad_driven5, niv=driven_cells/10+1, njv=3 }
local grid_driven6 = StructuredGrid:new{ psurface=quad_driven6, niv=driven_cells/10+1, njv=3 }
local grid_driven7 = StructuredGrid:new{ psurface=quad_driven7, niv=driven_cells/10+1, njv=3 }
local grid_driven8 = StructuredGrid:new{ psurface=quad_driven8, niv=driven_cells/10+1, njv=3 }
local grid_driven9 = StructuredGrid:new{ psurface=quad_driven9, niv=driven_cells/10+1, njv=3 }
local grid_driven10 = StructuredGrid:new{ psurface=quad_driven10, niv=driven_cells/10+1, njv=3 }


-- ==== Blocks ====
-- Helium block (left of contact)
blk_helium = FluidBlock:new{ grid=grid_helium, initialState=gas_left_of_contact }
-- Detonation-products block (right of contact to diaphragm)
blk_deto   = FluidBlock:new{ grid=grid_deto, initialState=gas_right_of_contact }
-- Driven block (downstream of diaphragm)
blk_driven1 = FluidBlock:new{ grid=grid_driven1, initialState=driven_gas }
blk_driven2 = FluidBlock:new{ grid=grid_driven2, initialState=driven_gas }
blk_driven3 = FluidBlock:new{ grid=grid_driven3, initialState=driven_gas }
blk_driven4 = FluidBlock:new{ grid=grid_driven4, initialState=driven_gas }
blk_driven5 = FluidBlock:new{ grid=grid_driven5, initialState=driven_gas }
blk_driven6 = FluidBlock:new{ grid=grid_driven6, initialState=driven_gas }
blk_driven7 = FluidBlock:new{ grid=grid_driven7, initialState=driven_gas }
blk_driven8 = FluidBlock:new{ grid=grid_driven8, initialState=driven_gas }
blk_driven9 = FluidBlock:new{ grid=grid_driven9, initialState=driven_gas }
blk_driven10 = FluidBlock:new{ grid=grid_driven10, initialState=driven_gas }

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

dx = 0.00005 -- 0.05 mm
make_history_points{
  x0 = x_deton_diap, y = 0.025, dx = dx,
  start_sensor = 0, end_sensor = 20
}

dx = 0.001
make_history_points{
  x0 = x_deton_diap+0.001, y = 0.025, dx = dx,
  start_sensor = 0, end_sensor = 40
}




