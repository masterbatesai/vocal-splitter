//! Procedural retro "chrome halftone" logo, rendered at the exact pixel size
//! it is displayed at (so the printed-dot texture stays crisp).

use ab_glyph::{point, Font, FontRef, PxScale, ScaleFont};

pub const LOGO_FONT: &[u8] = include_bytes!("../assets/RussoOne-Regular.ttf");

#[derive(Clone, Copy)]
struct Rgb(f32, f32, f32);

impl Rgb {
    fn hex(h: u32) -> Self {
        Rgb(((h >> 16) & 255) as f32 / 255.0, ((h >> 8) & 255) as f32 / 255.0, (h & 255) as f32 / 255.0)
    }
    fn mix(self, o: Rgb, t: f32) -> Rgb {
        let t = t.clamp(0.0, 1.0);
        Rgb(self.0 + (o.0 - self.0) * t, self.1 + (o.1 - self.1) * t, self.2 + (o.2 - self.2) * t)
    }
    fn scale(self, k: f32) -> Rgb {
        Rgb(self.0 * k, self.1 * k, self.2 * k)
    }
}

fn smoothstep(e0: f32, e1: f32, x: f32) -> f32 {
    let t = ((x - e0) / (e1 - e0)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// Amplitude-modulated halftone dot screen at 45 degrees: returns ink coverage.
fn halftone(x: f32, y: f32, darkness: f32, cell: f32) -> f32 {
    let u = (x + y) * std::f32::consts::FRAC_1_SQRT_2;
    let v = (x - y) * std::f32::consts::FRAC_1_SQRT_2;
    let fu = u.rem_euclid(cell) - cell * 0.5;
    let fv = v.rem_euclid(cell) - cell * 0.5;
    let d = (fu * fu + fv * fv).sqrt();
    let r = cell * 0.72 * darkness.clamp(0.0, 1.0).sqrt();
    smoothstep(r + 0.7, r - 0.7, d)
}

/// Rasterize one line of text, stretched to `target_w` x `cap_h`, slanted by `skew`,
/// into `mask` (width w) with the baseline at `baseline`.
#[allow(clippy::too_many_arguments)]
fn draw_line(mask: &mut [f32], w: usize, h: usize, font: &FontRef, text: &str, cx: f32, baseline: f32, target_w: f32, cap_h: f32, skew: f32, max_stretch: f32) {
    // measure at a reference scale
    let probe = 100.0;
    let measure = |sx: f32, sy: f32| -> (f32, f32) {
        let sf = font.as_scaled(PxScale { x: sx, y: sy });
        let mut x = 0.0;
        let mut prev = None;
        for c in text.chars() {
            let id = font.glyph_id(c);
            if let Some(p) = prev {
                x += sf.kern(p, id);
            }
            x += sf.h_advance(id);
            prev = Some(id);
        }
        // cap height from the 'H' outline
        let cap = font
            .outline_glyph(font.glyph_id('H').with_scale_and_position(PxScale { x: sx, y: sy }, point(0.0, 0.0)))
            .map(|g| -g.px_bounds().min.y)
            .unwrap_or(sy * 0.7);
        (x, cap)
    };
    let (_, cap100) = measure(probe, probe);
    let sy = probe * cap_h / cap100;
    let (wid, _) = measure(sy, sy);
    let stretch = (target_w / wid).clamp(0.6, max_stretch);
    let sx = sy * stretch;
    let scale = PxScale { x: sx, y: sy };
    let sf = font.as_scaled(scale);
    let (total, _) = measure(sx, sy);
    let mut x = cx - total / 2.0;
    let mut prev = None;
    for c in text.chars() {
        let id = font.glyph_id(c);
        if let Some(p) = prev {
            x += sf.kern(p, id);
        }
        let g = id.with_scale_and_position(scale, point(x, baseline));
        if let Some(og) = font.outline_glyph(g) {
            let b = og.px_bounds();
            og.draw(|gx, gy, cov| {
                let py = b.min.y as i32 + gy as i32;
                if py < 0 || py >= h as i32 {
                    return;
                }
                // italic slant: rows above the baseline move right
                let px = b.min.x + gx as f32 + skew * (baseline - py as f32);
                let x0 = px.floor() as i32;
                let fr = px - x0 as f32;
                for (xx, wgt) in [(x0, 1.0 - fr), (x0 + 1, fr)] {
                    if xx >= 0 && (xx as usize) < w {
                        let i = py as usize * w + xx as usize;
                        mask[i] = (mask[i] + cov * wgt).min(1.0);
                    }
                }
            });
        }
        x += sf.h_advance(id);
        prev = Some(id);
    }
}

/// Approximate Euclidean distance (in px) from every pixel to the nearest pixel
/// where `inside` is true (two-pass chamfer 3-4).
fn distance(inside: &[bool], w: usize, h: usize) -> Vec<f32> {
    let big = 1e6f32;
    let mut d: Vec<f32> = inside.iter().map(|&b| if b { 0.0 } else { big }).collect();
    let (a, b) = (1.0f32, std::f32::consts::SQRT_2);
    for y in 0..h {
        for x in 0..w {
            let i = y * w + x;
            let mut v = d[i];
            if x > 0 { v = v.min(d[i - 1] + a); }
            if y > 0 {
                v = v.min(d[i - w] + a);
                if x > 0 { v = v.min(d[i - w - 1] + b); }
                if x + 1 < w { v = v.min(d[i - w + 1] + b); }
            }
            d[i] = v;
        }
    }
    for y in (0..h).rev() {
        for x in (0..w).rev() {
            let i = y * w + x;
            let mut v = d[i];
            if x + 1 < w { v = v.min(d[i + 1] + a); }
            if y + 1 < h {
                v = v.min(d[i + w] + a);
                if x + 1 < w { v = v.min(d[i + w + 1] + b); }
                if x > 0 { v = v.min(d[i + w - 1] + b); }
            }
            d[i] = v;
        }
    }
    d
}

/// Render the logo as RGBA8 (`w * h * 4` bytes).
pub fn render(lines: &[&str], w: usize, h: usize) -> Vec<u8> {
    let font = FontRef::try_from_slice(LOGO_FONT).expect("logo font");
    let s = h as f32 / 200.0; // design units: 200 px tall
    let frame = (7.0 * s).round().max(3.0);
    let inner_w = w as f32 - 2.0 * frame;

    // ---- text mask ----
    let mut mask = vec![0f32; w * h];
    let n = lines.len().max(1) as f32;
    let top = frame + 14.0 * s;
    let bottom = h as f32 - frame - 14.0 * s;
    let gap = 12.0 * s;
    let cap_h = (bottom - top - gap * (n - 1.0)) / n;
    let skew = 0.20;
    let mut line_spans = Vec::new();
    for (k, text) in lines.iter().enumerate() {
        let base = top + cap_h * (k as f32 + 1.0) + gap * k as f32;
        line_spans.push((base - cap_h, base));
        draw_line(&mut mask, w, h, &font, text, w as f32 / 2.0 - skew * cap_h * 0.5, base, inner_w * 0.9 - skew * cap_h, cap_h, skew, 1.55);
    }
    let inside: Vec<bool> = mask.iter().map(|&m| m > 0.5).collect();
    let outside: Vec<bool> = inside.iter().map(|&b| !b).collect();
    let d_out = distance(&inside, w, h); // distance from letters, for outside pixels
    let d_in = distance(&outside, w, h); // distance from the edge, for inside pixels

    let outline = 4.0 * s;
    let rim = 2.6 * s;
    let cell = (4.2 * s).clamp(3.0, 7.0);
    let ink = Rgb::hex(0x0b0c0f);
    let paper = Rgb::hex(0xe9ebee);
    let letter_paper = Rgb::hex(0x9aa1ab);
    let rim_col = Rgb::hex(0xf4f6f8);
    let black = Rgb::hex(0x030405);
    let (cx, cy) = (w as f32 / 2.0, h as f32 / 2.0);
    let shadow_off = (5.0 * s).round() as isize;

    let mut out = vec![0u8; w * h * 4];
    for y in 0..h {
        for x in 0..w {
            let i = y * w + x;
            let (fx, fy) = (x as f32, y as f32);
            // silver halftone plate, darker towards the edges
            let nx = (fx - cx) / (w as f32 * 0.5);
            let ny = (fy - cy) / (h as f32 * 0.5);
            let vign = (nx * nx * 0.55 + ny * ny).sqrt();
            let plate_dark = 0.06 + 0.55 * smoothstep(0.25, 1.15, vign);
            let mut c = paper.mix(ink, halftone(fx, fy, plate_dark, cell));

            // soft drop shadow down-right of the letters
            let sx = x as isize - shadow_off;
            let sy = y as isize - shadow_off;
            if sx >= 0 && sy >= 0 && (sx as usize) < w && (sy as usize) < h {
                let ds = d_out[sy as usize * w + sx as usize];
                let sh = 1.0 - smoothstep(outline, outline + rim + 7.0 * s, ds);
                c = c.mix(Rgb::hex(0x14171c), sh * 0.75);
            }

            let dout = d_out[i];
            let din = d_in[i];
            if !inside[i] {
                // white rim, then black outline right at the letters
                let rim_a = 1.0 - smoothstep(outline + rim - 0.6, outline + rim + 0.6, dout);
                c = c.mix(rim_col, rim_a);
                let out_a = 1.0 - smoothstep(outline - 0.6, outline + 0.6, dout);
                c = c.mix(black, out_a);
            } else {
                // dotted dark fill, lighter at the top of each line, with a black inner edge
                let (t0, t1) = line_spans
                    .iter()
                    .copied()
                    .min_by(|a, b| {
                        let da = ((a.0 + a.1) / 2.0 - fy).abs();
                        let db = ((b.0 + b.1) / 2.0 - fy).abs();
                        da.partial_cmp(&db).unwrap()
                    })
                    .unwrap_or((0.0, h as f32));
                let v = ((fy - t0) / (t1 - t0)).clamp(0.0, 1.0);
                let dark = 0.38 + 0.6 * v;
                let mut f = letter_paper.mix(ink, halftone(fx, fy, dark, cell));
                // highlight band near the top edge (bevel)
                f = f.mix(Rgb::hex(0xdde2e8), (1.0 - smoothstep(0.0, 0.18, v)) * 0.55);
                c = black.mix(f, smoothstep(1.2 * s, 2.4 * s, din));
            }

            // frame: black border with a thin steel line inside
            let edge = fx.min(fy).min(w as f32 - 1.0 - fx).min(h as f32 - 1.0 - fy);
            if edge < frame {
                c = black;
                if (edge - frame * 0.45).abs() < 0.9 * s.max(1.0) {
                    c = Rgb::hex(0x7d838b);
                }
            } else if edge < frame + 3.0 * s {
                c = c.scale(0.55 + 0.45 * (edge - frame) / (3.0 * s)); // inner shadow
            }
            // faint scanlines
            if y % 2 == 1 {
                c = c.scale(0.94);
            }
            let o = i * 4;
            out[o] = (c.0 * 255.0).round().clamp(0.0, 255.0) as u8;
            out[o + 1] = (c.1 * 255.0).round().clamp(0.0, 255.0) as u8;
            out[o + 2] = (c.2 * 255.0).round().clamp(0.0, 255.0) as u8;
            out[o + 3] = 255;
        }
    }
    out
}
