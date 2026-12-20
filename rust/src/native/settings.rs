use super::MAX;
use std::{env, str::FromStr, sync::LazyLock};

fn option<T: FromStr>(name: &str) -> Option<T> {
    env::var(name).ok().filter(|v| !v.is_empty()).map(|v| {
        v.parse().unwrap_or_else(|_| panic!("invalid {name}={v}"))
    })
}

fn flag(name: &str, default: bool) -> bool {
    match option::<u8>(name) {
        None => default,
        Some(0) => false,
        Some(1) => true,
        _ => panic!("{name} must be 0 or 1"),
    }
}

fn media(name: &str) -> &'static str {
    match env::var(name).as_deref() {
        Err(_) | Ok("") | Ok("lazy") => "lazy",
        Ok("off") => "off",
        Ok("preload") => "preload",
        _ => panic!("{name} must be off, lazy or preload"),
    }
}

pub struct Settings {
    pub gpu: i32,
    pub memory: String,
    pub layers: Option<usize>,
    pub mlp_cache: bool,
    pub vram_mib: usize,
    pub max_tokens: usize,
    pub max_batch: usize,
    pub wait_ms: Option<f64>,
    pub idle_secs: Option<u64>,
    pub graphs: bool,
    pub warmup: bool,
    pub prefix_tokens: usize,
    pub chunk: Option<usize>,
    pub vision: &'static str,
    pub audio: &'static str,
}

pub static SETTINGS: LazyLock<Settings> = LazyLock::new(|| {
    let memory = option::<String>("D1_MEMORY").unwrap_or_else(|| "auto".into());
    let layers = option::<usize>("D1_RAM_LAYERS");
    assert!(layers.unwrap_or(0) <= 24, "D1_RAM_LAYERS must be 0..24");
    let max_tokens = option("D1_MAX_TOKENS").unwrap_or(MAX);
    assert!((1..=MAX).contains(&max_tokens), "D1_MAX_TOKENS must be 1..{MAX}");
    let max_batch = option("D1_MAX_BATCH").unwrap_or(4);
    assert!(max_batch > 0, "D1_MAX_BATCH must be positive");
    let wait_ms = option::<f64>("D1_BATCH_WAIT_MS");
    if let Some(ms) = wait_ms {
        assert!(ms.is_finite() && ms >= 0., "D1_BATCH_WAIT_MS must be nonnegative");
    }
    let chunk = option::<usize>("D1_MLP_CHUNK_SIZE");
    if let Some(n) = chunk {
        assert!((1..=MAX).contains(&n) && n % 128 == 0,
            "D1_MLP_CHUNK_SIZE must be a multiple of 128 up to {MAX}");
    }
    let prefix_tokens = if flag("D1_PREFIX_CACHE", true) {
        let n = option::<usize>("D1_PREFIX_CACHE_TOKENS").unwrap_or(8192).min(max_tokens);
        if n < 512 { 0 } else { n / 128 * 128 }
    } else {
        0
    };
    Settings {
        gpu: option("D1_GPU").unwrap_or(0),
        memory,
        layers,
        mlp_cache: flag("D1_MLP_CACHE", false),
        vram_mib: option("D1_VRAM_MIB").unwrap_or(0),
        max_tokens,
        max_batch,
        wait_ms,
        idle_secs: option("D1_IDLE_SECS"),
        graphs: flag("D1_GRAPHS", true),
        warmup: flag("D1_WARMUP", false),
        prefix_tokens,
        chunk,
        vision: media("D1_VISION"),
        audio: media("D1_AUDIO"),
    }
});
