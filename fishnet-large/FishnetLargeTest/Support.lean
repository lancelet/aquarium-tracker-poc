/-!
What every test file uses: a way to record a check and its outcome.
-/

namespace FishnetLargeTest

/-- A run of checks, counting the ones that fail. -/
abbrev TestM := StateRefT Nat IO

/-- Record one check: print its name and outcome, and count it if it failed. -/
def check (name : String) (passed : Bool) (detail : String := "") : TestM Unit := do
  unless passed do modify (· + 1)
  let note := if detail.isEmpty then "" else s!"  ({detail})"
  IO.println s!"  {if passed then "ok  " else "FAIL"}  {name}{note}"

/-- Run the checks of one module under its name. Returns how many failed. -/
def suite (module : String) (checks : TestM Unit) : IO Nat := do
  IO.println module
  let ((), failed) ← checks.run 0
  return failed

def isError {α : Type} : Except String α → Bool
  | .error _ => true
  | .ok _ => false

end FishnetLargeTest
