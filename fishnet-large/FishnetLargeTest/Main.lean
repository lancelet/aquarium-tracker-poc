import FishnetLargeTest.Image
import FishnetLargeTest.Image.Codec

/-!
Runs every test: `lake test`, from the project directory. One test file for each file of `FishnetLarge`,
at the same path under `FishnetLargeTest`.
-/

open FishnetLargeTest

def main : IO UInt32 := do
  let mut failed := 0
  failed := failed + (← suite "FishnetLarge.Image" Image.tests)
  failed := failed + (← suite "FishnetLarge.Image.Codec" Image.Codec.tests)
  IO.println (if failed == 0 then "all passed" else s!"{failed} FAILED")
  return if failed == 0 then 0 else 1
