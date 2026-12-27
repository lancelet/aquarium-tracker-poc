import Lake
open Lake DSL System

package «fishnet-large»

/- On macOS the Lean toolchain's own libraries are built for macOS 15, while the linker assumes 14 unless told
   otherwise, and warns about every one of them. Naming the version stops that. Other systems need nothing. -/
def linkArgs : Array String :=
  if System.Platform.isOSX then #["-mmacosx-version-min=15.0"] else #[]

/-- The C side of `FishnetLarge.Image.Codec`: `c/fishnet_image.c`, which includes the two stb files beside it. -/
target fishnet_image.o pkg : FilePath := do
  let oFile := pkg.buildDir / "c" / "fishnet_image.o"
  let srcJob ← inputTextFile <| pkg.dir / "c" / "fishnet_image.c"
  let includes := #["-I", (← getLeanIncludeDir).toString, "-I", (pkg.dir / "c").toString]
  buildO oFile srcJob (includes ++ #["-O2", "-fPIC"] ++ linkArgs) #[] "cc"

extern_lib libfishnet_image pkg := do
  let oFile ← fishnet_image.o.fetch
  buildStaticLib (pkg.staticLibDir / nameToStaticLib "fishnet_image") #[oFile]

/-- The project's modules: every file under `FishnetLarge/`. -/
@[default_target]
lean_lib FishnetLarge

@[default_target]
lean_exe «fishnet-large» where
  root := `Main
  moreLinkArgs := linkArgs

/-- The tests: one file for each file of `FishnetLarge`, at the same path under `FishnetLargeTest/`. -/
lean_lib FishnetLargeTest where
  globs := #[.submodules `FishnetLargeTest]

/-- `lake test` builds and runs this. -/
@[test_driver]
lean_exe tests where
  root := `FishnetLargeTest.Main
  moreLinkArgs := linkArgs
