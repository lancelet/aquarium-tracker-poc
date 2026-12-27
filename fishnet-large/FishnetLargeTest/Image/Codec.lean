import FishnetLarge.Image.Codec
import FishnetLargeTest.Image

/-!
Tests of `FishnetLarge.Image.Codec`, run from the project directory.

The reference pixels in `FishnetLargeTest/Image/fixtures/*.rgb` were decoded from the image files
beside them by ffmpeg, a decoder that shares no code with ours.
-/

open FishnetLarge

namespace FishnetLargeTest.Image.Codec

/-- Largest and mean absolute difference between two byte arrays of one size. -/
def difference (a b : ByteArray) : Nat × Float := Id.run do
  let mut largest := 0
  let mut total := 0
  for i in [0:a.size] do
    let d := if a[i]! ≥ b[i]! then (a[i]! - b[i]!).toNat else (b[i]! - a[i]!).toNat
    largest := max largest d
    total := total + d
  return (largest, total.toFloat / a.size.toFloat)

def fixture (name : String) : IO ByteArray :=
  IO.FS.readBinFile ("FishnetLargeTest" / "Image" / "fixtures" / name)

def tests : TestM Unit := do
  -- Format detection
  let image := sample 37 23
  check "detect: PNG signature" (Image.Format.detect? Image.Format.pngSignature == some .png)
  check "detect: JPEG signature" (Image.Format.detect? Image.Format.jpegSignature == some .jpeg)
  check "detect: nothing in no bytes" (Image.Format.detect? ByteArray.empty == none)
  check "detect: nothing in a cut-off signature" (Image.Format.detect? ⟨#[0x89, 0x50, 0x4E]⟩ == none)
  check "detect: nothing in other bytes" (Image.Format.detect? "GIF89a".toUTF8 == none)

  -- PNG is lossless: what goes in comes out
  match Image.encode .png image with
  | .error e => check "PNG: encodes" false e
  | .ok png =>
    check "PNG: encoded bytes are detected as PNG" (Image.Format.detect? png == some .png)
    match Image.decode png with
    | .error e => check "PNG: decodes what was encoded" false e
    | .ok back =>
      check "PNG: round trip keeps the size" (back.width == image.width && back.height == image.height)
      check "PNG: round trip keeps every byte" (back.pixels == image.pixels)
    check "PNG: accepted when PNG is expected" (!isError (Image.decode png (expect := some .png)))
    check "PNG: refused when JPEG is expected" (isError (Image.decode png (expect := some .jpeg)))
    check "PNG: cut short is an error, not a crash" (isError (Image.decode (png.extract 0 (png.size / 2))))
    check "PNG: signature alone is an error" (isError (Image.decode Image.Format.pngSignature))

  -- A width and height that differ, and an odd size, catch rows and columns swapped
  for (w, h) in [(1, 1), (1, 7), (7, 1), (64, 48), (5, 300)] do
    let img := sample w h
    let same := match Image.encode .png img >>= (Image.decode ·) with
      | .ok back => back.width == w && back.height == h && back.pixels == img.pixels
      | .error _ => false
    check s!"PNG: round trip at {w} by {h}" same

  -- JPEG is lossy: close, not equal
  match Image.encode .jpeg image { quality := 95 } with
  | .error e => check "JPEG: encodes" false e
  | .ok jpeg =>
    check "JPEG: encoded bytes are detected as JPEG" (Image.Format.detect? jpeg == some .jpeg)
    match Image.decode jpeg with
    | .error e => check "JPEG: decodes what was encoded" false e
    | .ok back =>
      check "JPEG: round trip keeps the size" (back.width == image.width && back.height == image.height)
      let (largest, mean) := difference back.pixels image.pixels
      check "JPEG: round trip at quality 95 is close" (mean < 3.0 && largest < 32) s!"mean {mean}, largest {largest}"
    check "JPEG: refused when PNG is expected" (isError (Image.decode jpeg (expect := some .png)))
    check "JPEG: cut short is an error, not a crash" (isError (Image.decode (jpeg.extract 0 20)))
    match Image.encode .jpeg image { quality := 20 }, Image.encode .jpeg image with
    | .ok low, .ok standard =>
      check "JPEG: lower quality gives fewer bytes" (low.size < jpeg.size) s!"{low.size} against {jpeg.size}"
      check "JPEG: default quality lies between" (low.size < standard.size && standard.size < jpeg.size)
    | _, _ => check "JPEG: encodes at other qualities" false
    match Image.encode .jpeg image { quality := 0 }, Image.encode .jpeg image { quality := 1000 } with
    | .ok a, .ok b => check "JPEG: out-of-range quality still encodes" (!a.isEmpty && !b.isEmpty)
    | _, _ => check "JPEG: out-of-range quality still encodes" false

  -- What cannot be decoded or encoded
  check "decode: no bytes is an error" (isError (Image.decode ByteArray.empty))
  check "decode: text is an error" (isError (Image.decode "not an image".toUTF8))
  let empty : Image := ⟨0, 0, ByteArray.empty, rfl⟩
  check "encode: no pixels is an error (PNG)" (isError (Image.encode .png empty))
  check "encode: no pixels is an error (JPEG)" (isError (Image.encode .jpeg empty))

  -- Against an independent decoder
  let reference ← fixture "frame.rgb"
  match Image.decode (← fixture "frame.png") with
  | .error e => check "fixture PNG: decodes" false e
  | .ok img =>
    check "fixture PNG: 64 by 48" (img.width == 64 && img.height == 48)
    check "fixture PNG: every byte as ffmpeg decodes it" (img.pixels == reference)
  match Image.decode (← fixture "grey.png") with
  | .error e => check "fixture grey PNG: decodes" false e
  | .ok img =>
    check "fixture grey PNG: comes out with three channels" (img.pixels.size == 64 * 48 * 3)
    check "fixture grey PNG: every byte as ffmpeg decodes it" (img.pixels == (← fixture "grey.rgb"))
  match Image.decode (← fixture "frame.jpg") with
  | .error e => check "fixture JPEG: decodes" false e
  | .ok img =>
    check "fixture JPEG: 64 by 48" (img.width == 64 && img.height == 48)
    let (largest, mean) := difference img.pixels (← fixture "frame_jpg.rgb")
    check "fixture JPEG: close to ffmpeg's decode" (mean < 2.0 && largest < 24) s!"mean {mean}, largest {largest}"
    let (largest, mean) := difference img.pixels reference
    check "fixture JPEG: close to the picture it was made from" (mean < 4.0) s!"mean {mean}, largest {largest}"

end FishnetLargeTest.Image.Codec
