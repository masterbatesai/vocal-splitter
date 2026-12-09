//! Retro "demoscene" look: black panels, steel borders, square corners,
//! a halftone chrome logo and a segmented progress strip.

use std::sync::Arc;

use eframe::egui::{self, Color32, CornerRadius, FontData, FontDefinitions, FontFamily, Stroke, TextureHandle, Vec2};

pub const BG_TOP: Color32 = Color32::from_rgb(0x10, 0x15, 0x22);
pub const BG_BOTTOM: Color32 = Color32::from_rgb(0x04, 0x05, 0x08);
pub const FIELD: Color32 = Color32::from_rgb(0x00, 0x00, 0x00);
pub const STEEL: Color32 = Color32::from_rgb(0xc9, 0xcd, 0xd3);
pub const STEEL_DIM: Color32 = Color32::from_rgb(0x6c, 0x72, 0x7b);
pub const TEXT: Color32 = Color32::from_rgb(0xec, 0xee, 0xf1);
pub const LABEL: Color32 = Color32::from_rgb(0xd6, 0xd9, 0xde);
pub const ACCENT: Color32 = Color32::from_rgb(0x8f, 0xa9, 0xcc);
pub const WARN: Color32 = Color32::from_rgb(0xe8, 0x8a, 0x7a);

/// Fonts: Tahoma Bold (like old Windows tools) when it's installed, else egui's default.
fn load_fonts(ctx: &egui::Context) {
    let mut fonts = FontDefinitions::default();
    let proportional = [
        "C:\\Windows\\Fonts\\tahomabd.ttf",
        "C:\\Windows\\Fonts\\verdanab.ttf",
        "C:\\Windows\\Fonts\\arialbd.ttf",
        "/System/Library/Fonts/Supplemental/Tahoma Bold.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    ];
    // The log's font, then regular-weight fonts for letters it lacks (Lucida
    // Console has no Azerbaijani "ə"): taking them from the bold font above made
    // them look too big and heavy.
    let monospace = [
        "C:\\Windows\\Fonts\\lucon.ttf",
        "C:\\Windows\\Fonts\\consola.ttf",
        "C:\\Windows\\Fonts\\CascadiaMono.ttf",
        "C:\\Windows\\Fonts\\segoeui.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf",
    ];
    let add = |fonts: &mut FontDefinitions, path: &str| -> Option<String> {
        let bytes = std::fs::read(path).ok()?;
        let name = format!("sys-{path}");
        fonts.font_data.insert(name.clone(), Arc::new(FontData::from_owned(bytes)));
        Some(name)
    };
    let prop_name = proportional.iter().find_map(|p| add(&mut fonts, p));
    if let Some(name) = &prop_name {
        fonts.families.entry(FontFamily::Proportional).or_default().insert(0, name.clone());
    }
    let mono: Vec<String> = monospace.iter().filter_map(|p| add(&mut fonts, p)).collect();
    let fam = fonts.families.entry(FontFamily::Monospace).or_default();
    for (i, name) in mono.into_iter().enumerate() {
        fam.insert(i, name);
    }
    // Last resort for anything still missing.
    if let Some(name) = prop_name {
        fam.push(name);
    }
    ctx.set_fonts(fonts);
}

pub fn apply(ctx: &egui::Context) {
    load_fonts(ctx);
    let mut style = (*ctx.style()).clone();
    use egui::{FontId, TextStyle};
    style.text_styles = [
        (TextStyle::Small, FontId::proportional(11.5)),
        (TextStyle::Body, FontId::proportional(14.0)),
        (TextStyle::Button, FontId::proportional(14.5)),
        (TextStyle::Heading, FontId::proportional(20.0)),
        (TextStyle::Monospace, FontId::monospace(12.0)),
    ]
    .into();
    style.spacing.item_spacing = egui::vec2(8.0, 5.0);
    style.spacing.button_padding = egui::vec2(10.0, 4.0);
    style.spacing.interact_size.y = 24.0;
    style.spacing.combo_height = 300.0;
    style.spacing.scroll = egui::style::ScrollStyle::solid();
    style.spacing.scroll.bar_width = 8.0;

    let mut v = egui::Visuals::dark();
    v.panel_fill = BG_BOTTOM;
    v.window_fill = Color32::from_rgb(0x0b, 0x0e, 0x15);
    v.extreme_bg_color = FIELD;
    v.text_edit_bg_color = Some(FIELD);
    v.faint_bg_color = Color32::from_rgb(0x12, 0x16, 0x1f);
    v.override_text_color = Some(TEXT);
    v.window_corner_radius = CornerRadius::ZERO;
    v.menu_corner_radius = CornerRadius::ZERO;
    v.window_stroke = Stroke::new(1.5_f32, STEEL);
    v.window_shadow = egui::Shadow::NONE;
    v.popup_shadow = egui::Shadow::NONE;
    v.slider_trailing_fill = true;
    v.handle_shape = egui::style::HandleShape::Rect { aspect_ratio: 0.5 };
    v.selection.bg_fill = Color32::from_rgb(0x34, 0x44, 0x62);
    v.selection.stroke = Stroke::new(1.0_f32, TEXT);

    let w = &mut v.widgets;
    for wv in [&mut w.noninteractive, &mut w.inactive, &mut w.hovered, &mut w.active, &mut w.open] {
        wv.corner_radius = CornerRadius::ZERO;
        wv.expansion = 0.0;
    }
    w.noninteractive.bg_stroke = Stroke::new(1.0_f32, STEEL_DIM);
    w.noninteractive.bg_fill = FIELD;
    w.noninteractive.weak_bg_fill = FIELD;
    w.noninteractive.fg_stroke = Stroke::new(1.0_f32, LABEL);
    w.inactive.bg_fill = Color32::from_rgb(0x2a, 0x30, 0x3a); // slider rails, checkbox fill
    w.inactive.weak_bg_fill = FIELD; // buttons
    w.inactive.bg_stroke = Stroke::new(1.5_f32, STEEL);
    w.inactive.fg_stroke = Stroke::new(1.5_f32, TEXT);
    w.hovered.bg_fill = Color32::from_rgb(0x3a, 0x46, 0x5a);
    w.hovered.weak_bg_fill = Color32::from_rgb(0x18, 0x1f, 0x2d);
    w.hovered.bg_stroke = Stroke::new(1.5_f32, Color32::WHITE);
    w.hovered.fg_stroke = Stroke::new(1.5_f32, Color32::WHITE);
    w.active.bg_fill = Color32::from_rgb(0x4a, 0x5a, 0x78);
    w.active.weak_bg_fill = Color32::from_rgb(0x26, 0x30, 0x45);
    w.active.bg_stroke = Stroke::new(1.5_f32, Color32::WHITE);
    w.active.fg_stroke = Stroke::new(1.5_f32, Color32::WHITE);
    w.open = w.active;
    style.visuals = v;
    ctx.set_style(style);
}

/// Dark blue-black gradient with faint scanlines behind everything.
pub fn paint_background(ui: &egui::Ui) {
    let rect = ui.max_rect().expand(16.0);
    let painter = ui.painter();
    let mut mesh = egui::Mesh::default();
    mesh.colored_vertex(rect.left_top(), BG_TOP);
    mesh.colored_vertex(rect.right_top(), BG_TOP);
    mesh.colored_vertex(rect.left_bottom(), BG_BOTTOM);
    mesh.colored_vertex(rect.right_bottom(), BG_BOTTOM);
    mesh.add_triangle(0, 1, 2);
    mesh.add_triangle(1, 3, 2);
    painter.add(egui::Shape::mesh(mesh));
    let line = Color32::from_rgba_unmultiplied(0, 0, 0, 60);
    let mut y = rect.top();
    while y < rect.bottom() {
        painter.hline(rect.x_range(), y, Stroke::new(1.0_f32, line));
        y += 3.0;
    }
}

/// "Product Name:" style label above a field.
pub fn label(ui: &mut egui::Ui, text: &str) {
    ui.add_space(2.0);
    ui.label(egui::RichText::new(text).color(LABEL).size(14.0));
}

/// Black box with a steel border, like the read-only fields of old tools.
pub fn field_frame() -> egui::Frame {
    egui::Frame::new().fill(FIELD).stroke(Stroke::new(1.5_f32, STEEL)).inner_margin(egui::Margin::symmetric(6, 4))
}

/// Segmented progress strip.
pub fn progress_strip(ui: &mut egui::Ui, frac: f32, busy: bool) {
    let h = 14.0;
    let (rect, _) = ui.allocate_exact_size(egui::vec2(ui.available_width(), h), egui::Sense::hover());
    let p = ui.painter();
    p.rect_filled(rect, 0.0, Color32::from_rgb(0x1c, 0x1f, 0x25));
    p.rect_stroke(rect, 0.0, Stroke::new(1.5_f32, Color32::from_rgb(0x55, 0x5b, 0x64)), egui::StrokeKind::Inside);
    let inner = rect.shrink(3.0);
    p.rect_filled(inner, 0.0, Color32::from_rgb(0x07, 0x08, 0x0b));
    let filled = inner.width() * frac.clamp(0.0, 1.0);
    let seg: f32 = 7.0;
    let mut x = inner.left();
    let t = ui.input(|i| i.time) as f32;
    while x + 1.0 < inner.left() + filled {
        let w = (seg - 2.0).min(inner.left() + filled - x);
        let k = ((x - inner.left()) / inner.width()).clamp(0.0, 1.0);
        let mut c = lerp(Color32::from_rgb(0x46, 0x62, 0x8c), Color32::from_rgb(0xa9, 0xc1, 0xe0), k);
        if busy {
            // a soft shimmer running along the bar while working
            let wave = ((x * 0.05 - t * 6.0).sin() * 0.5 + 0.5) * 0.25;
            c = lerp(c, Color32::WHITE, wave);
        }
        p.rect_filled(egui::Rect::from_min_size(egui::pos2(x, inner.top()), egui::vec2(w, inner.height())), 0.0, c);
        x += seg;
    }
}

fn lerp(a: Color32, b: Color32, t: f32) -> Color32 {
    let f = |x: u8, y: u8| (x as f32 + (y as f32 - x as f32) * t).round() as u8;
    Color32::from_rgb(f(a.r(), b.r()), f(a.g(), b.g()), f(a.b(), b.b()))
}

/// A row of equally wide chunky buttons. Returns the index clicked.
pub fn button_row(ui: &mut egui::Ui, labels: &[(&str, bool)]) -> Option<usize> {
    let n = labels.len() as f32;
    let gap = 10.0;
    let w = ((ui.available_width() - gap * (n - 1.0)) / n).floor();
    let mut clicked = None;
    ui.horizontal(|ui| {
        ui.spacing_mut().item_spacing.x = gap;
        for (i, (text, enabled)) in labels.iter().enumerate() {
            let b = egui::Button::new(egui::RichText::new(*text).size(15.0).strong()).min_size(egui::vec2(w, 30.0));
            if ui.add_enabled(*enabled, b).clicked() {
                clicked = Some(i);
            }
        }
    });
    clicked
}

/// The logo, rendered at the exact pixel size it is shown at.
#[derive(Default)]
pub struct Logo {
    tex: Option<(usize, TextureHandle)>,
}

/// Logo banner height limit (points).
const LOGO_MAX_H: f32 = 104.0;

impl Logo {
    pub fn show(&mut self, ui: &mut egui::Ui) {
        let ppp = ui.ctx().pixels_per_point();
        let width = ui.available_width();
        let px_w = ((width * ppp).round() as usize).max(64);
        // a one-line banner, at most LOGO_MAX_H tall, so the controls get the room
        let height = (width * 0.17).min(LOGO_MAX_H);
        let px_h = ((height * ppp).round() as usize).max(24);
        let resizing = ui.ctx().input(|i| i.pointer.any_down());
        let stale = self.tex.as_ref().map(|(w, _)| *w != px_w).unwrap_or(true);
        if stale && (self.tex.is_none() || !resizing) {
            let rgba = vocal_splitter::logo::render(&["VOCAL SPLITTER"], px_w, px_h);
            let img = egui::ColorImage::from_rgba_unmultiplied([px_w, px_h], &rgba);
            let tex = ui.ctx().load_texture("logo", img, egui::TextureOptions::LINEAR);
            self.tex = Some((px_w, tex));
        }
        if let Some((_, tex)) = &self.tex {
            let size = Vec2::new(width, height);
            ui.add(egui::Image::new((tex.id(), size)));
        }
    }
}
