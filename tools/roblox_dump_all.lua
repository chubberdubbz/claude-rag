-- Copies every script in the place into ServerStorage.ZZSrcAll so they can be saved as ONE file.
-- Run in the Studio command bar, then right-click ServerStorage.ZZSrcAll > Save to File... (.rbxmx),
-- and run tools/rbx_extract.py on that file. Nothing in the game itself is changed.
-- Copies are disabled and named with their full path (e.g. "ReplicatedStorage.Shop.Prices").
-- Skipped: anything under an instance whose name contains "Backup" or starts with "ZZ".
local SS = game:GetService("ServerStorage")
local old = SS:FindFirstChild("ZZSrcAll")
if old then old:Destroy() end
local out = Instance.new("Folder")
out.Name = "ZZSrcAll"

local function skipped(inst)
	local a = inst.Parent
	while a and a ~= game do
		if string.find(a.Name, "Backup", 1, true) or string.sub(a.Name, 1, 2) == "ZZ" then return true end
		a = a.Parent
	end
	return false
end

local count, chars, skip = 0, 0, 0
for _, name in ipairs({ "Workspace", "ReplicatedFirst", "ReplicatedStorage", "ServerScriptService",
	"ServerStorage", "StarterGui", "StarterPack", "StarterPlayer", "Lighting", "SoundService" }) do
	for _, d in ipairs(game:GetService(name):GetDescendants()) do
		if d:IsA("LuaSourceContainer") then
			if skipped(d) then
				skip += 1
			else
				local ok, copy = pcall(function() return d:Clone() end)
				if ok and copy then
					copy:ClearAllChildren()
					copy.Name = d:GetFullName()
					if copy:IsA("BaseScript") then copy.Enabled = false end
					copy.Parent = out
					count += 1
					chars += #copy.Source
				end
			end
		end
	end
end
out.Parent = SS
game:GetService("Selection"):Set({ out })
print(string.format("ZZSrcAll: %d scripts, %d characters (%d backups skipped). Now right-click ServerStorage.ZZSrcAll > Save to File...", count, chars, skip))
