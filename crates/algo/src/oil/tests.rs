use photocraft_geom::Rect;

use super::{Field, MAXC, hash01, lic, round_i32, round_index};

/// The LIC looks up tangents and bristle noise by rounded sample position; the replacements
/// for `f32::round` must agree with it over every position a tile can produce, and agree with
/// `f32::clamp` at the ends, including non-finite input.
#[test]
fn rounding_matches_the_standard_library() {
    let mut v = -40.0f32;
    while v <= 2100.0 {
        assert_eq!(round_i32(v), v.round() as i32, "round_i32({v})");
        for n in [1usize, 2, 33, 256, 2048] {
            let want = (v.round().clamp(0.0, (n - 1) as f32)) as usize;
            assert_eq!(round_index(v, n), want, "round_index({v}, {n})");
        }
        v += 0.25;
    }
    // The binade crossings where an `f32` sum `v + 0.5` rounds up (0.5 - 2^-25), the ties, and
    // the largest non-integer `f32`.
    let below_half = f32::from_bits(0x3eff_ffff);
    for v in [below_half, -below_half, 0.5, -0.5, 1.5, -1.5, 2.5, -2.5, 8_388_607.5, -8_388_607.5, 8_388_608.0, 3.0e9, -3.0e9] {
        assert_eq!(round_i32(v), v.round() as i32, "round_i32({v:e})");
        for n in [1usize, 2, 33] {
            let want = (v.round().clamp(0.0, (n - 1) as f32)) as usize;
            assert_eq!(round_index(v, n), want, "round_index({v:e}, {n})");
        }
    }
    assert_eq!(round_i32(f32::NAN), f32::NAN.round() as i32);
    for n in [1usize, 8] {
        assert_eq!(round_index(f32::NEG_INFINITY, n), (f32::NEG_INFINITY.clamp(0.0, (n - 1) as f32)) as usize);
        assert_eq!(round_index(f32::INFINITY, n), ((n - 1) as f32) as usize);
    }
}

/// Stage 5 as it was before the stroke walks were batched, kept verbatim as the oracle for
/// [`lic`]: one pixel at a time, each direction walked and sampled step by step.
fn lic_reference<const LIGHTING: bool>(f: &Field, win: Rect, r1: Rect, len: f32) -> (Vec<f32>, Vec<f32>) {
    let (p, tangent, ww, wh, n) = (f.p, f.tangent, f.ww, f.wh, f.n);
    let (rw, rh) = (r1.width() as usize, r1.height() as usize);
    let h = (len / 10.0).max(1.0);
    let steps = (len / h).ceil() as i32;
    let mut col = vec![0.0f32; rw * rh * n];
    let mut bristle = if LIGHTING { vec![0.0f32; rw * rh] } else { Vec::new() };
    let sample = |x: f32, y: f32, acc: &mut [f32], k: f32| {
        let x = x.clamp(0.0, (ww - 1) as f32);
        let y = y.clamp(0.0, (wh - 1) as f32);
        let (x0, y0) = (x as usize, y as usize);
        let (x1, y1) = ((x0 + 1).min(ww - 1), (y0 + 1).min(wh - 1));
        let (ax, ay) = (x - x0 as f32, y - y0 as f32);
        let w00 = (1.0 - ax) * (1.0 - ay) * k;
        let w10 = ax * (1.0 - ay) * k;
        let w01 = (1.0 - ax) * ay * k;
        let w11 = ax * ay * k;
        let (i00, i10, i01, i11) = ((y0 * ww + x0) * n, (y0 * ww + x1) * n, (y1 * ww + x0) * n, (y1 * ww + x1) * n);
        for c in 0..acc.len() {
            acc[c] += p[i00 + c] * w00 + p[i10 + c] * w10 + p[i01 + c] * w01 + p[i11 + c] * w11;
        }
    };
    let mut acc = [0.0f32; MAXC];
    for ry in 0..rh {
        for rx in 0..rw {
            let (dx, dy) = ((r1.x0 - win.x0) as f32 + rx as f32, (r1.y0 - win.y0) as f32 + ry as f32);
            acc[..n].fill(0.0);
            let mut wsum = 0.0;
            let mut nsum = 0.0;
            sample(dx, dy, &mut acc[..n], 1.0);
            wsum += 1.0;
            if LIGHTING {
                nsum += hash01(win.x0 + dx as i32, win.y0 + dy as i32, 71, 0);
            }
            for dir in [1.0f32, -1.0] {
                let (mut qx, mut qy) = (dx, dy);
                let (mut px, mut py) = (0.0f32, 0.0f32);
                for k in 1..=steps {
                    let ti = round_index(qy, wh) * ww + round_index(qx, ww);
                    let (mut tx, mut ty) = tangent[ti];
                    if k == 1 {
                        tx *= dir;
                        ty *= dir;
                    } else if tx * px + ty * py < 0.0 {
                        tx = -tx;
                        ty = -ty;
                    }
                    px = tx;
                    py = ty;
                    qx += tx * h;
                    qy += ty * h;
                    let wk = 1.0 - k as f32 / (steps + 1) as f32;
                    sample(qx, qy, &mut acc[..n], wk);
                    wsum += wk;
                    if LIGHTING {
                        nsum += wk * hash01(win.x0 + round_i32(qx), win.y0 + round_i32(qy), 71, 0);
                    }
                }
            }
            let o = (ry * rw + rx) * n;
            for c in 0..n {
                col[o + c] = acc[c] / wsum;
            }
            if LIGHTING {
                bristle[ry * rw + rx] = nsum / wsum - 0.5;
            }
        }
    }
    (col, bristle)
}

/// A small deterministic generator, so the fields are reproducible.
fn rng(state: &mut u64) -> f32 {
    *state ^= *state << 13;
    *state ^= *state >> 7;
    *state ^= *state << 17;
    (*state >> 40) as f32 / (1u64 << 24) as f32
}

/// Batching the stroke walks changes only the order in which independent pixels and directions
/// are worked on, so every colour and bristle sample must keep the reference's exact bits, for
/// every window shape, channel count, stroke length, lighting mode and field, including
/// NaN tangents and non-finite samples, and for row widths that leave a partial batch.
#[test]
fn stroke_walk_matches_the_reference() {
    let mut seed = 0x9e37_79b9_7f4a_7c15u64;
    let mut cases = 0;
    for (ww, wh) in [(1usize, 1usize), (1, 9), (9, 1), (5, 5), (6, 3), (37, 19)] {
        for (ox, oy) in [(0, 0), (-7, 13), (1021, 2047)] {
            let win = Rect::new(ox, oy, ox + ww as i32, oy + wh as i32);
            let mut r1s = vec![win, Rect::new(ox, oy, ox + 1, oy + 1), Rect::new(win.x1 - 1, win.y1 - 1, win.x1, win.y1)];
            if ww > 2 && wh > 2 {
                // Interior, a top edge, and widths 3 and 6 (partial batches).
                r1s.push(Rect::new(ox + 1, oy + 1, win.x1 - 1, win.y1 - 1));
                r1s.push(Rect::new(ox, oy, ox + 3.min(ww as i32), oy + 1));
                r1s.push(Rect::new(ox + 1, oy + 1, ox + 1 + 6.min(ww as i32 - 1), oy + 2));
            }
            for n in 1..=5usize {
                for field in 0..3 {
                    let tangent: Vec<(f32, f32)> = (0..ww * wh)
                        .map(|i| match field {
                            0 => {
                                let a = rng(&mut seed) * std::f32::consts::TAU;
                                (a.cos(), a.sin())
                            }
                            1 => (std::f32::consts::FRAC_1_SQRT_2, std::f32::consts::FRAC_1_SQRT_2),
                            _ => match i % 7 {
                                0 => (f32::NAN, 0.5),
                                // No ±∞: stage 4 only yields unit vectors (or NaN from a
                                // non-finite tensor), and an infinite step would saturate
                                // `round_i32` and overflow `win.x0 + ..` in both versions.
                                1 => (1.0, 0.0),
                                2 => (0.0, -1.0),
                                _ => {
                                    let a = rng(&mut seed) * std::f32::consts::TAU;
                                    (a.cos(), a.sin())
                                }
                            },
                        })
                        .collect();
                    let p: Vec<f32> = (0..ww * wh * n)
                        .map(|i| match (field, i % 11) {
                            (2, 0) => f32::NAN,
                            (2, 1) => -0.75,
                            (2, 2) => 3.5,
                            _ => rng(&mut seed),
                        })
                        .collect();
                    let f = Field { p: &p, tangent: &tangent, ww, wh, n };
                    for stylization in [0.1f32, 1.0, 4.0, 10.0] {
                        let len = super::stroke_len(stylization);
                        for &r1 in &r1s {
                            let (got, want) = (lic::<true>(&f, win, r1, len), lic_reference::<true>(&f, win, r1, len));
                            same(&got, &want, &format!("lit {ww}x{wh} at ({ox},{oy}) r1 {r1:?} n {n} field {field} stylization {stylization}"));
                            let (got, want) = (lic::<false>(&f, win, r1, len), lic_reference::<false>(&f, win, r1, len));
                            same(&got, &want, &format!("unlit {ww}x{wh} at ({ox},{oy}) r1 {r1:?} n {n} field {field} stylization {stylization}"));
                            cases += 1;
                        }
                    }
                }
            }
        }
    }
    assert!(cases > 1000, "only {cases} cases ran");
}

fn same(got: &(Vec<f32>, Vec<f32>), want: &(Vec<f32>, Vec<f32>), what: &str) {
    assert_eq!(got.0.len(), want.0.len(), "colour length, {what}");
    assert_eq!(got.1.len(), want.1.len(), "bristle length, {what}");
    for (i, (g, w)) in got.0.iter().zip(&want.0).enumerate() {
        assert_eq!(g.to_bits(), w.to_bits(), "colour sample {i}: {g} != {w}, {what}");
    }
    for (i, (g, w)) in got.1.iter().zip(&want.1).enumerate() {
        assert_eq!(g.to_bits(), w.to_bits(), "bristle sample {i}: {g} != {w}, {what}");
    }
}
