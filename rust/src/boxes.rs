// LiquidAI/d1-2B uses prompt version 1 and integer thousandths for edges.
use serde_json::{json, Value};

pub const LIMIT: usize = 16;
const LEGEND:&str="Each edge is a number from 0 to 999, in thousandths of the picture: top and bottom from its top edge, left and right from its left edge.";

pub fn instructions(many: bool) -> String {
    if many {
        format!("\n\nEvery one of them, 16 at most, in reading order (left edge, then top). Present k is yes when there are at least k. {LEGEND} Reply with yes or no at each present, then its top, bottom, left and right.")
    } else {
        format!("\n\nPresence is yes or no. {LEGEND} Reply with yes or no at present, then one number at top, bottom, left and right.")
    }
}

pub fn markers(
    suffix: &mut String,
    head: usize,
    many: bool,
    count: usize,
    positions: &mut Vec<usize>,
) {
    for k in 1..=count {
        for name in ["present", "top", "bottom", "left", "right"] {
            if !positions.is_empty() {
                suffix.push('\n')
            }
            suffix.push_str(name);
            if many {
                suffix.push_str(&format!(" {k}"))
            }
            suffix.push(':');
            positions.push(head + suffix.len() - 1);
        }
    }
}

#[derive(Clone, Copy)]
struct Rect {
    top: f64,
    bottom: f64,
    left: f64,
    right: f64,
}
impl Rect {
    fn new([t, b, l, r]: [f64; 4]) -> Self {
        fn ordered(a: f64, b: f64) -> (f64, f64) {
            if a < b {
                return (a, b);
            }
            let mid = ((a + b) * 0.5).clamp(0.0005, 0.9995);
            (mid - 0.0005, mid + 0.0005)
        }
        let (top, bottom) = ordered(t, b);
        let (left, right) = ordered(l, r);
        Self {
            top,
            bottom,
            left,
            right,
        }
    }
    fn area(self) -> f64 {
        (self.bottom - self.top) * (self.right - self.left)
    }
    fn overlaps(self, b: Self) -> bool {
        let h = (self.bottom.min(b.bottom) - self.top.max(b.top)).max(0.);
        let w = (self.right.min(b.right) - self.left.max(b.left)).max(0.);
        let intersection = w * h;
        intersection / (self.area() + b.area() - intersection) >= 0.5
    }
    fn json(self) -> Value {
        json!({"top":self.top,"bottom":self.bottom,"left":self.left,"right":self.right})
    }
}

fn radical_inverse(mut i: usize, base: usize) -> f64 {
    let (mut value, mut scale) = (0., 1.);
    while i > 0 {
        scale /= base as f64;
        value += (i % base) as f64 * scale;
        i /= base;
    }
    value
}

// Confidence uses the same 512 deterministic Halton draws as the checkpoint.
fn rectangle(mut edges: [Vec<f64>; 4]) -> (Rect, f64) {
    for row in &mut edges {
        let mut sum = 0.;
        for p in row {
            sum += *p;
            *p = sum;
        }
    }
    let sample = |levels: [f64; 4]| {
        Rect::new(std::array::from_fn(|j| {
            let row = &edges[j];
            row.partition_point(|&p| p < levels[j]).min(row.len() - 1) as f64 / 1000.
        }))
    };
    let median = sample([0.5; 4]);
    let hits = (1..=512)
        .filter(|&i| median.overlaps(sample([2, 3, 5, 7].map(|b| radical_inverse(i, b)))))
        .count();
    (median, hits as f64 / 512.)
}

pub fn answer(
    many: bool,
    blocks: usize,
    mut distribution: impl FnMut(bool) -> Vec<f64>,
    calibrate: impl Fn(&str, f64) -> f64,
) -> Value {
    let mut presence = Vec::with_capacity(blocks);
    let mut found = 1.0_f64;
    let mut results = vec![];
    for _ in 0..blocks {
        let yes = distribution(true)[0];
        found = found.min(calibrate(
            if many { "found:boxes" } else { "found:box" },
            yes,
        ));
        presence.push(found);
        // Consume all slots, even for absent objects, to keep later questions aligned.
        let edges = std::array::from_fn(|_| distribution(false));
        if found >= 0.5 {
            let (rect, raw) = rectangle(edges);
            let confidence = calibrate(if many { "boxes" } else { "box" }, raw);
            results.push((
                rect,
                json!({"box":rect.json(),"found":found,"confidence":confidence}),
            ));
        }
    }
    if !many {
        let mut value = results
            .pop()
            .map(|(_, v)| v)
            .unwrap_or_else(|| json!({"box":null,"found":found,"confidence":0.0}));
        value["type"] = json!("box");
        return value;
    }
    results.sort_by(|(a, _), (b, _)| a.left.total_cmp(&b.left).then(a.top.total_cmp(&b.top)));
    let boxes: Vec<_> = results.into_iter().map(|(_, v)| v).collect();
    json!({"type":"boxes","count":boxes.len(),"at_least":boxes.len()==blocks,"presence":presence,"boxes":boxes})
}
