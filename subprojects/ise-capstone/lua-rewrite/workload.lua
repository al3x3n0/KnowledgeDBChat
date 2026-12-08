local mode, n, rounds = assert(arg[1]), assert(tonumber(arg[2])), assert(tonumber(arg[3]))
local mask = 0xffffffff
local total = 0
local suffixes = {
  string.rep("abcdef0123456789", 5),
  string.rep("0123456789!abcdefgh", 6),
  string.rep("lua table lookups ", 3),
}

for round = 1, rounds do
  if mode == "string_table" or mode == "short_keys" then
    local t = {}
    local suffix = mode == "short_keys" and "" or suffixes[round % #suffixes + 1]
    for i = 1, n do
      t[string.pack("<I4", i) .. suffix] = (i * 17 + round) & mask
    end
    for i = n, 1, -1 do
      local v = assert(t[string.pack("<I4", i) .. suffix])
      assert(v == (i * 17 + round) & mask)
      total = (total + v) & mask
    end
  elseif mode == "numeric_table" then
    local t = {}
    for i = 1, n do t[i * 3] = i ~ round end
    for i = 1, n do
      local v = assert(t[i * 3]); assert(v == i ~ round)
      total = (total + v) & mask
    end
  elseif mode == "parse" then
    for i = 1, n do
      local fn = assert(load("local t={" .. i .. ",3,5}; return t[1]*t[2]+t[3]", "scaled workload", "t"))
      local v = fn(); assert(v == i * 3 + 5)
      total = (total + v) & mask
    end
  else
    error("unknown workload: " .. mode)
  end
end

print(mode, n, rounds, total)
