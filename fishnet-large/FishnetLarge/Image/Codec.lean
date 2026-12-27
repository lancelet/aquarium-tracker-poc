import FishnetLarge.Image

/-!
# PNG and JPEG, in memory

`Image.decode` turns the bytes of a PNG or JPEG file into an `Image`; `Image.encode` turns an `Image`
into such bytes. Neither touches a file. The codecs themselves are C (`c/fishnet_image.c`, around
stb_image); what they return is checked here before it becomes an `Image`.
-/

namespace FishnetLarge
namespace Image

/-- The file formats images are read from and written to. -/
inductive Format where
  | png
  | jpeg
deriving Repr, DecidableEq, Inhabited

namespace Format

def name : Format → String
  | png  => "PNG"
  | jpeg => "JPEG"

/-- The eight bytes every PNG file starts with. -/
def pngSignature : ByteArray := ⟨#[0x89, 0x50, 0x4E, 0x47, 0x0D, 0x0A, 0x1A, 0x0A]⟩

/-- The three bytes every JPEG file starts with. -/
def jpegSignature : ByteArray := ⟨#[0xFF, 0xD8, 0xFF]⟩

/-- Does `bytes` begin with `signature`? -/
def startsWith (bytes signature : ByteArray) : Bool :=
  signature.size ≤ bytes.size && (List.range signature.size).all fun i => bytes[i]! == signature[i]!

/-- The format `bytes` claims to be, by its opening signature. Says nothing about what follows. -/
def detect? (bytes : ByteArray) : Option Format :=
  if startsWith bytes pngSignature then some png
  else if startsWith bytes jpegSignature then some jpeg
  else none

/-- JPEG's one setting. Out-of-range values are brought into 1 to 100. -/
structure JpegOptions where
  quality : Nat := 90
deriving Repr

/-- The settings an encoder of each format takes: none for PNG. -/
abbrev Options : Format → Type
  | png  => Unit
  | jpeg => JpegOptions

instance : (format : Format) → Inhabited format.Options
  | png  => ⟨()⟩
  | jpeg => ⟨{}⟩

end Format

@[extern "fishnet_image_decode"]
private opaque decodeRaw (bytes : @& ByteArray) : Except String (Nat × Nat × ByteArray)

@[extern "fishnet_image_encode_png"]
private opaque encodePngRaw (width height : UInt32) (pixels : @& ByteArray) : ByteArray

@[extern "fishnet_image_encode_jpeg"]
private opaque encodeJpegRaw (width height quality : UInt32) (pixels : @& ByteArray) : ByteArray

/-- The picture held in the bytes of a PNG or JPEG file. With `expect`, any other format is refused. -/
def decode (bytes : ByteArray) (expect : Option Format := none) : Except String Image := do
  let some format := Format.detect? bytes
    | throw "neither a PNG nor a JPEG"
  if let some wanted := expect then
    unless format = wanted do
      throw s!"expected a {wanted.name}, found a {format.name}"
  let (width, height, pixels) ← (decodeRaw bytes).mapError (s!"{format.name} decoder: " ++ ·)
  match Image.ofBytes? width height pixels with
  | some image => pure image
  | none => throw s!"{format.name} decoder returned {pixels.size} bytes for {width} by {height} pixels"

/-- The largest pixel array the encoders take: their C library counts in 32-bit signed integers. -/
def maxEncodedBytes : Nat := 2 ^ 31 - 1

/-- `image` as the bytes of a file of the given format. Fails for an image with no pixels, or too large. -/
def encode (format : Format) (image : Image) (options : format.Options := default) :
    Except String ByteArray := do
  if image.width = 0 ∨ image.height = 0 then
    throw s!"cannot encode an image of {image.width} by {image.height} pixels"
  if image.pixels.size > maxEncodedBytes then
    throw s!"image of {image.width} by {image.height} pixels is too large to encode"
  let width := image.width.toUInt32
  let height := image.height.toUInt32
  let bytes :=
    match format, options with
    | .png, () => encodePngRaw width height image.pixels
    | .jpeg, options =>
      encodeJpegRaw width height (min 100 (max 1 options.quality)).toUInt32 image.pixels
  if bytes.isEmpty then
    throw s!"{format.name} encoder failed"
  pure bytes

end Image
end FishnetLarge
