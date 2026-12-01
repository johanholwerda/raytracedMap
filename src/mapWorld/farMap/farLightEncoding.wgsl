// The light of a far map tile in its atlas (see farTileShade.wgsl, farMapComposite.wgsl): linear and unbounded (the
// lit color times the exposure, as toDisplay takes it), in 0 to 1 as sqrt(x / (1 + x)): bounded, and its steps spread
// over the range much as on the screen (the 8 bits and the BC1 of the atlas band no more than the display colors did).
// decodeLight undoes it.

fn encodeLight(x : vec3<f32>) -> vec3<f32> {
  let v = max(x, vec3(0.));
  return sqrt(v / (1. + v));
}

fn decodeLight(s : vec3<f32>) -> vec3<f32> {
  let q = min(s * s, vec3(.999));
  return q / (1. - q);
}
