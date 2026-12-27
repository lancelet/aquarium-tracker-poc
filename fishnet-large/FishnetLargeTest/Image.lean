import FishnetLarge.Image
import FishnetLargeTest.Support

/-! Tests of `FishnetLarge.Image`. -/

open FishnetLarge

namespace FishnetLargeTest.Image

/-- An image of made-up but repeatable pixels: smooth ramps (which JPEG keeps well) with a little noise. -/
def sample (width height : Nat) : Image :=
  let pixels : ByteArray := Id.run do
    let mut bytes := ByteArray.emptyWithCapacity (height * width * 3)
    let mut seed := 12345
    for y in [0:height] do
      for x in [0:width] do
        seed := (seed * 1103515245 + 12345) % 2147483648
        let noise := seed / 65536 % 8
        bytes := bytes.push (x * 255 / width + noise).toUInt8
        bytes := bytes.push (y * 255 / height + noise).toUInt8
        bytes := bytes.push ((x + y) * 127 / (width + height) + noise).toUInt8
    return bytes
  match Image.ofBytes? width height pixels with
  | some image => image
  | none => ⟨0, 0, ByteArray.empty, rfl⟩

def tests : TestM Unit := do
  let bytes (n : Nat) : ByteArray := ⟨Array.replicate n 7⟩
  check "ofBytes?: three bytes a pixel is accepted" ((Image.ofBytes? 4 2 (bytes 24)).isSome)
  check "ofBytes?: keeps width, height and bytes" <|
    match Image.ofBytes? 4 2 (bytes 24) with
    | some image => image.width == 4 && image.height == 2 && image.pixels == bytes 24
    | none => false
  check "ofBytes?: one byte short is refused" ((Image.ofBytes? 4 2 (bytes 23)).isNone)
  check "ofBytes?: one byte over is refused" ((Image.ofBytes? 4 2 (bytes 25)).isNone)
  check "ofBytes?: one byte a pixel is refused" ((Image.ofBytes? 4 2 (bytes 8)).isNone)
  check "ofBytes?: no pixels and no bytes is accepted" ((Image.ofBytes? 0 0 ByteArray.empty).isSome)
  check "ofBytes?: no width but some bytes is refused" ((Image.ofBytes? 0 5 (bytes 15)).isNone)
  let image := sample 37 23
  check "sample: has the size asked for" (image.width == 37 && image.height == 23)

end FishnetLargeTest.Image
