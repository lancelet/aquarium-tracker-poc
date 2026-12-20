//! Mark animals in a chunk of aquarium video by hand.
//!
//! The app shows the video; a click on an animal asks the worker (aqt/worker.py
//! on the GPU machine) to outline it with SAM 2.1, and "Track" follows every
//! marked animal through the chunk. See the help line in the window for keys.
//!
//! Usage: aqt-mark [worker URL, default http://127.0.0.1:8765]

use std::collections::HashMap;
use std::time::{Duration, Instant};

use eframe::egui::{
    self, Align2, Color32, ColorImage, FontId, Key, PointerButton, Pos2, Rect, Sense, Shape,
    Stroke, TextureHandle, TextureOptions, Vec2,
};
use serde::de::DeserializeOwned;
use serde::Deserialize;
use serde_json::{json, Value};

const PALETTE: [Color32; 10] = [
    Color32::from_rgb(255, 225, 0),
    Color32::from_rgb(255, 0, 255),
    Color32::from_rgb(255, 140, 0),
    Color32::from_rgb(255, 255, 255),
    Color32::from_rgb(255, 90, 150),
    Color32::from_rgb(0, 255, 255),
    Color32::from_rgb(255, 200, 120),
    Color32::from_rgb(230, 130, 255),
    Color32::from_rgb(255, 60, 60),
    Color32::from_rgb(200, 255, 0),
];

#[derive(Deserialize, Clone)]
struct Info {
    frames: usize,
    width: f32,
    height: f32,
    fps: f32,
}

#[derive(Deserialize, Clone)]
struct Outline {
    track: u32,
    class: String,
    polygons: Vec<Vec<[f32; 2]>>,
}

#[derive(Deserialize)]
struct Status {
    state: String,
    frame: usize,
    error: Option<String>,
}

#[derive(Deserialize)]
struct Clicked {
    track: u32,
    masks: Vec<Outline>,
}

struct Api {
    base: String,
    agent: ureq::Agent,
}

impl Api {
    fn error(e: ureq::Error) -> String {
        match e {
            ureq::Error::Status(code, response) => {
                let body: Value = response.into_json().unwrap_or(Value::Null);
                format!(
                    "{code}: {}",
                    body["error"].as_str().unwrap_or("request failed")
                )
            }
            other => format!("cannot reach the worker: {other}"),
        }
    }

    fn get<T: DeserializeOwned>(&self, path: &str) -> Result<T, String> {
        let response = self
            .agent
            .get(&format!("{}{path}", self.base))
            .call()
            .map_err(Self::error)?;
        response.into_json().map_err(|e| e.to_string())
    }

    fn post<T: DeserializeOwned>(&self, path: &str, body: Value) -> Result<T, String> {
        let response = self
            .agent
            .post(&format!("{}{path}", self.base))
            .send_json(body)
            .map_err(Self::error)?;
        response.into_json().map_err(|e| e.to_string())
    }

    fn frame(&self, index: usize) -> Result<Vec<u8>, String> {
        let response = self
            .agent
            .get(&format!("{}/frame/{index}", self.base))
            .call()
            .map_err(Self::error)?;
        let mut bytes = Vec::new();
        std::io::Read::read_to_end(&mut response.into_reader(), &mut bytes)
            .map_err(|e| e.to_string())?;
        Ok(bytes)
    }
}

struct App {
    api: Api,
    info: Info,
    frame: usize,
    jpegs: HashMap<usize, Vec<u8>>,
    texture: Option<(usize, TextureHandle)>,
    outlines: HashMap<usize, Vec<Outline>>,
    selected: Option<u32>,
    class: String,
    zoom: f32,
    pan: Vec2,
    playing: bool,
    last_step: Instant,
    tracking: Option<usize>,
    last_poll: Instant,
    message: String,
}

fn inside(point: [f32; 2], ring: &[[f32; 2]]) -> bool {
    let mut hit = false;
    let mut j = ring.len() - 1;
    for i in 0..ring.len() {
        let (a, b) = (ring[i], ring[j]);
        if (a[1] > point[1]) != (b[1] > point[1])
            && point[0] < (b[0] - a[0]) * (point[1] - a[1]) / (b[1] - a[1]) + a[0]
        {
            hit = !hit;
        }
        j = i;
    }
    hit
}

impl App {
    fn new(api: Api) -> Result<Self, String> {
        let info: Info = api.get("/info")?;
        Ok(Self {
            api,
            info,
            frame: 0,
            jpegs: HashMap::new(),
            texture: None,
            outlines: HashMap::new(),
            selected: None,
            class: "shrimp".into(),
            zoom: 1.0,
            pan: Vec2::ZERO,
            playing: false,
            last_step: Instant::now(),
            tracking: None,
            last_poll: Instant::now(),
            message: String::new(),
        })
    }

    fn report<T>(&mut self, result: Result<T, String>) -> Option<T> {
        match result {
            Ok(value) => Some(value),
            Err(error) => {
                self.message = error;
                None
            }
        }
    }

    fn ensure_frame(&mut self, ctx: &egui::Context) {
        if matches!(&self.texture, Some((index, _)) if *index == self.frame) {
            return;
        }
        if !self.jpegs.contains_key(&self.frame) {
            let fetched = self.api.frame(self.frame);
            if let Some(bytes) = self.report(fetched) {
                self.jpegs.insert(self.frame, bytes);
            }
        }
        if let Some(bytes) = self.jpegs.get(&self.frame) {
            match image::load_from_memory(bytes) {
                Ok(decoded) => {
                    let rgb = decoded.to_rgb8();
                    let size = [rgb.width() as usize, rgb.height() as usize];
                    let picture = ColorImage::from_rgb(size, rgb.as_raw());
                    let handle = ctx.load_texture("frame", picture, TextureOptions::LINEAR);
                    self.texture = Some((self.frame, handle));
                }
                Err(error) => self.message = format!("bad frame: {error}"),
            }
        }
    }

    fn ensure_outlines(&mut self) {
        if !self.outlines.contains_key(&self.frame) {
            let fetched = self
                .api
                .get::<Vec<Outline>>(&format!("/masks/{}", self.frame));
            if let Some(list) = self.report(fetched) {
                self.outlines.insert(self.frame, list);
            }
        }
    }

    fn click(&mut self, at: [f32; 2], track: Option<u32>, positive: bool) {
        let body = json!({"frame": self.frame, "x": at[0], "y": at[1], "positive": positive,
                          "track": track, "class": self.class});
        let result = self.api.post::<Clicked>("/click", body);
        if let Some(clicked) = self.report(result) {
            self.selected = Some(clicked.track);
            self.outlines.insert(self.frame, clicked.masks);
            self.message = format!("{} {} marked; press T to track", self.class, clicked.track);
        }
    }

    fn set_class(&mut self, class: &str) {
        self.class = class.into();
        if let Some(track) = self.selected {
            let result = self
                .api
                .post::<Value>("/class", json!({"track": track, "class": class}));
            if self.report(result).is_some() {
                self.outlines.clear();
            }
        }
    }

    fn delete(&mut self, from_here: bool) {
        let Some(track) = self.selected else { return };
        let from = if from_here {
            json!(self.frame)
        } else {
            Value::Null
        };
        let result = self
            .api
            .post::<Value>("/delete", json!({"track": track, "from_frame": from}));
        if self.report(result).is_some() {
            self.outlines.clear();
            self.selected = None;
            self.message = if from_here {
                format!("track {track} cut from frame {}", self.frame)
            } else {
                format!("track {track} deleted")
            };
        }
    }

    fn start_tracking(&mut self) {
        let result = self.api.post::<Value>("/track", json!({}));
        if self.report(result).is_some() {
            self.tracking = Some(0);
            self.message = "tracking...".into();
        }
    }

    fn poll_tracking(&mut self) {
        if self.tracking.is_none() || self.last_poll.elapsed() < Duration::from_millis(500) {
            return;
        }
        self.last_poll = Instant::now();
        let result = self.api.get::<Status>("/status");
        if let Some(status) = self.report(result) {
            if status.state == "tracking" {
                self.tracking = Some(status.frame);
            } else {
                self.tracking = None;
                self.outlines.clear();
                self.message = match status.error {
                    Some(error) => format!("tracking failed: {error}"),
                    None => "tracking finished; check the result, then Save".into(),
                };
            }
        }
    }

    fn save(&mut self) {
        let result = self.api.post::<Value>("/save", json!({}));
        if let Some(saved) = self.report(result) {
            self.message = format!(
                "saved {} tracks, {} outlines to {}",
                saved["tracks"],
                saved["annotations"],
                saved["path"].as_str().unwrap_or("?")
            );
        }
    }

    fn step(&mut self, by: i64) {
        let last = self.info.frames.saturating_sub(1) as i64;
        self.frame = (self.frame as i64 + by).clamp(0, last) as usize;
    }

    fn keys(&mut self, ctx: &egui::Context) {
        let (shift, pressed) = ctx.input(|i| {
            let keys = [
                Key::S,
                Key::F,
                Key::T,
                Key::X,
                Key::Delete,
                Key::Backspace,
                Key::Escape,
                Key::Space,
                Key::ArrowLeft,
                Key::ArrowRight,
            ];
            (
                i.modifiers.shift,
                keys.into_iter()
                    .filter(|k| i.key_pressed(*k))
                    .collect::<Vec<_>>(),
            )
        });
        for key in pressed {
            match key {
                Key::S => self.set_class("shrimp"),
                Key::F => self.set_class("fish"),
                Key::T => self.start_tracking(),
                Key::X => self.delete(true),
                Key::Delete | Key::Backspace => self.delete(false),
                Key::Escape => self.selected = None,
                Key::Space => self.playing = !self.playing,
                Key::ArrowLeft => self.step(if shift { -10 } else { -1 }),
                Key::ArrowRight => self.step(if shift { 10 } else { 1 }),
                _ => {}
            }
        }
    }
}

impl eframe::App for App {
    fn update(&mut self, ctx: &egui::Context, _frame: &mut eframe::Frame) {
        self.keys(ctx);
        self.poll_tracking();
        if self.playing && self.last_step.elapsed().as_secs_f32() >= 1.0 / self.info.fps {
            self.last_step = Instant::now();
            if self.frame + 1 < self.info.frames {
                self.frame += 1;
            } else {
                self.playing = false;
            }
        }

        egui::TopBottomPanel::top("controls").show(ctx, |ui| {
            ui.horizontal(|ui| {
                if ui.button(if self.playing { "Pause" } else { "Play" }).clicked() {
                    self.playing = !self.playing;
                }
                let last = self.info.frames.saturating_sub(1);
                ui.spacing_mut().slider_width = 420.0;
                ui.add(egui::Slider::new(&mut self.frame, 0..=last).text("frame"));
                ui.label(format!("{:.2} s", self.frame as f32 / self.info.fps));
                ui.separator();
                ui.label("new marks:");
                ui.selectable_value(&mut self.class, "shrimp".to_string(), "shrimp (S)");
                ui.selectable_value(&mut self.class, "fish".to_string(), "fish (F)");
                ui.separator();
                if ui.add_enabled(self.tracking.is_none(), egui::Button::new("Track (T)")).clicked() {
                    self.start_tracking();
                }
                if ui.add_enabled(self.tracking.is_none(), egui::Button::new("Save")).clicked() {
                    self.save();
                }
                if ui.button("Fit").clicked() {
                    self.zoom = 1.0;
                    self.pan = Vec2::ZERO;
                }
            });
            if let Some(done) = self.tracking {
                let fraction = done as f32 / self.info.frames.max(1) as f32;
                ui.add(egui::ProgressBar::new(fraction).text(format!("tracking: frame {done} of {}", self.info.frames)));
            }
            ui.horizontal(|ui| {
                let count = self.outlines.get(&self.frame).map_or(0, |list| list.len());
                ui.label(format!("{count} outlined on this frame"));
                if let Some(track) = self.selected {
                    ui.separator();
                    ui.label(format!("selected: track {track}"));
                }
                if !self.message.is_empty() {
                    ui.separator();
                    ui.label(&self.message);
                }
            });
            ui.small(
                "Click an unmarked animal to mark it. Click an outline to select it. With one selected: \
                 Alt-click adds to it, Shift-click removes from it, S/F sets its class, Delete removes it, \
                 X cuts it from this frame on, Esc deselects. Scroll to zoom, right-drag to pan, \
                 arrows step (Shift: 10), Space plays.",
            );
        });

        egui::CentralPanel::default().show(ctx, |ui| {
            self.ensure_frame(ctx);
            self.ensure_outlines();
            let area = ui.available_rect_before_wrap();
            let response = ui.allocate_rect(area, Sense::click_and_drag());
            let fit = (area.width() / self.info.width).min(area.height() / self.info.height);

            // Zoom about the pointer, so the animal under it stays put.
            if let Some(pointer) = response.hover_pos() {
                let (scroll, pinch) = ctx.input(|i| (i.raw_scroll_delta.y, i.zoom_delta()));
                let factor = pinch * (scroll * 0.002).exp();
                if factor != 1.0 {
                    let old = fit * self.zoom;
                    self.zoom = (self.zoom * factor).clamp(1.0, 16.0);
                    let new = fit * self.zoom;
                    let origin = area.center() + self.pan
                        - Vec2::new(self.info.width, self.info.height) * old / 2.0;
                    let image_point = (pointer - origin) / old;
                    let new_origin = pointer - image_point * new;
                    self.pan = new_origin
                        + Vec2::new(self.info.width, self.info.height) * new / 2.0
                        - area.center();
                }
            }
            if response.dragged_by(PointerButton::Secondary)
                || response.dragged_by(PointerButton::Middle)
            {
                self.pan += response.drag_delta();
            }

            let scale = fit * self.zoom;
            let size = Vec2::new(self.info.width, self.info.height) * scale;
            let origin = area.center() + self.pan - size / 2.0;
            let to_screen =
                |p: [f32; 2]| Pos2::new(origin.x + p[0] * scale, origin.y + p[1] * scale);
            let painter = ui.painter_at(area);
            if let Some((_, texture)) = &self.texture {
                let uv = Rect::from_min_max(Pos2::new(0.0, 0.0), Pos2::new(1.0, 1.0));
                painter.image(
                    texture.id(),
                    Rect::from_min_size(origin, size),
                    uv,
                    Color32::WHITE,
                );
            }

            let outlines = self.outlines.get(&self.frame).cloned().unwrap_or_default();
            for outline in &outlines {
                let chosen = self.selected == Some(outline.track);
                let colour = PALETTE[outline.track as usize % PALETTE.len()];
                let stroke = Stroke::new(if chosen { 3.0_f32 } else { 1.5_f32 }, colour);
                let mut top_left = Pos2::new(f32::MAX, f32::MAX);
                for ring in &outline.polygons {
                    let points: Vec<Pos2> = ring.iter().map(|p| to_screen(*p)).collect();
                    for p in &points {
                        if p.y < top_left.y {
                            top_left = *p;
                        }
                    }
                    painter.add(Shape::closed_line(points, stroke));
                }
                if top_left.y < f32::MAX {
                    let label = format!("{} {}", outline.class, outline.track);
                    let at = top_left - Vec2::new(0.0, 4.0);
                    painter.text(
                        at + Vec2::splat(1.0),
                        Align2::LEFT_BOTTOM,
                        &label,
                        FontId::proportional(13.0),
                        Color32::BLACK,
                    );
                    painter.text(
                        at,
                        Align2::LEFT_BOTTOM,
                        &label,
                        FontId::proportional(13.0),
                        colour,
                    );
                }
            }

            if response.clicked() && self.tracking.is_none() {
                if let Some(pointer) = response.interact_pointer_pos() {
                    let at = [
                        (pointer.x - origin.x) / scale,
                        (pointer.y - origin.y) / scale,
                    ];
                    let on_image = at[0] >= 0.0
                        && at[1] >= 0.0
                        && at[0] < self.info.width
                        && at[1] < self.info.height;
                    let (shift, alt) = ctx.input(|i| (i.modifiers.shift, i.modifiers.alt));
                    let hit = outlines
                        .iter()
                        .find(|o| {
                            o.polygons
                                .iter()
                                .any(|ring| ring.len() >= 3 && inside(at, ring))
                        })
                        .map(|o| o.track);
                    if on_image {
                        match (self.selected, shift, alt, hit) {
                            (Some(track), true, _, _) => self.click(at, Some(track), false),
                            (Some(track), _, true, _) => self.click(at, Some(track), true),
                            (_, _, _, Some(track)) => self.selected = Some(track),
                            _ => self.click(at, None, true),
                        }
                    }
                }
            }
        });

        if self.playing || self.tracking.is_some() {
            ctx.request_repaint_after(Duration::from_millis(15));
        }
    }
}

fn main() -> Result<(), String> {
    let base = std::env::args()
        .nth(1)
        .unwrap_or_else(|| "http://127.0.0.1:8765".into());
    let agent = ureq::AgentBuilder::new()
        .timeout(Duration::from_secs(60))
        .build();
    let api = Api {
        base: base.trim_end_matches('/').to_string(),
        agent,
    };
    let app = App::new(api).map_err(|e| {
        format!("{e}\nIs the worker running and the tunnel open? e.g. ssh -N -L 8765:127.0.0.1:8765 <gpu machine>")
    })?;
    let options = eframe::NativeOptions {
        viewport: egui::ViewportBuilder::default().with_inner_size([1500.0, 950.0]),
        ..Default::default()
    };
    eframe::run_native(
        "Aquarium marking",
        options,
        Box::new(|_cc| Ok(Box::new(app))),
    )
    .map_err(|e| e.to_string())
}
