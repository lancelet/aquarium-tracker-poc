namespace FishnetLarge

/-- A colour picture of `width` by `height` pixels.

`pixels` holds three bytes a pixel (red, green, blue), row by row from the top. -/
structure Image where
  width   : Nat
  height  : Nat
  pixels  : ByteArray
  size_eq : pixels.size = height * width * 3

def Image.ofBytes? (width height : Nat) (pixels : ByteArray) : Option Image :=
  if h : pixels.size = height * width * 3
    then some ⟨width, height, pixels, h⟩
    else none

end FishnetLarge
