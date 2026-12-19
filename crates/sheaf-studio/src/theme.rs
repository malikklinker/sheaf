//! Obsidian palette presets and live `$XDG_STATE_HOME/desktop-theme/theme.json` loader.
//!
//! Models the dark OLED hierarchy from `malik-nix-config`: deep black canvas,
//! subtle surface elevation, whisper `alpha(text, 0.08..0.12)` borders, and one accent.

use rune::Color;
use serde::Deserialize;
use std::path::PathBuf;

fn hex(code: &str) -> Color {
    rune::hex(code).unwrap_or(Color::WHITE)
}

#[derive(Clone, Debug)]
pub struct StudioTheme {
    pub slug: String,
    #[allow(dead_code)]
    pub name: String,
    pub bg: Color,
    pub surface: Color,
    pub elevated: Color,
    pub overlay: Color,
    pub text: Color,
    pub subtext: Color,
    pub muted: Color,
    pub accent: Color,
    pub danger: Color,
}

#[derive(Deserialize)]
struct DesktopThemeJson {
    slug: Option<String>,
    name: Option<String>,
    colors: Option<DesktopThemeColors>,
}

#[derive(Deserialize)]
struct DesktopThemeColors {
    background: Option<String>,
    surface: Option<String>,
    overlay: Option<String>,
    muted: Option<String>,
    subtext: Option<String>,
    text: Option<String>,
    accent: Option<String>,
    red: Option<String>,
}

const PRESET_ORDER: &[&str] = &[
    "oled",
    "ink",
    "void-amethyst",
    "mono",
    "glacier",
    "sakura",
    "violet",
    "crimson",
    "emerald",
];

impl StudioTheme {
    /// Loads a named preset or reads the user's live desktop theme (`theme.json`).
    pub fn load(choice: Option<&str>) -> Self {
        match choice.map(|s| s.trim().to_ascii_lowercase()).as_deref() {
            None | Some("") | Some("desktop") | Some("auto") => {
                Self::from_desktop_json().unwrap_or_else(|| Self::preset("oled"))
            }
            Some(slug) => Self::preset(slug),
        }
    }

    pub fn preset(slug: &str) -> Self {
        match slug {
            "oled" => Self {
                slug: "oled".into(),
                name: "OLED".into(),
                bg: hex("#000000"),
                surface: hex("#000000"),
                elevated: hex("#101113"),
                overlay: hex("#1b1e21"),
                text: hex("#f1f4f6"),
                subtext: hex("#b8bfc5"),
                muted: hex("#929aa2"),
                accent: hex("#94dce8"),
                danger: hex("#ff8093"),
            },
            "ink" => Self {
                slug: "ink".into(),
                name: "Ink".into(),
                bg: hex("#090b0e"),
                surface: hex("#13171b"),
                elevated: hex("#1b2126"),
                overlay: hex("#252c30"),
                text: hex("#f3eee6"),
                subtext: hex("#bdc4c7"),
                muted: hex("#929da4"),
                accent: hex("#fbb66f"),
                danger: hex("#ff8d79"),
            },
            "void-amethyst" | "void_amethyst" | "amethyst" => Self {
                slug: "void-amethyst".into(),
                name: "Void Amethyst".into(),
                bg: hex("#000000"),
                surface: hex("#08060d"),
                elevated: hex("#100c1a"),
                overlay: hex("#171126"),
                text: hex("#cfc8de"),
                subtext: hex("#877aa6"),
                muted: hex("#51456e"),
                accent: hex("#b486f5"),
                danger: hex("#ec6a98"),
            },
            "glacier" => Self {
                slug: "glacier".into(),
                name: "Obsidian Glacier".into(),
                bg: hex("#04070d"),
                surface: hex("#0a0f19"),
                elevated: hex("#101726"),
                overlay: hex("#152033"),
                text: hex("#eef6fc"),
                subtext: hex("#8ea4bf"),
                muted: hex("#6d829e"),
                accent: hex("#38bdf8"),
                danger: hex("#fb7185"),
            },
            "sakura" => Self {
                slug: "sakura".into(),
                name: "Obsidian Sakura".into(),
                bg: hex("#07040a"),
                surface: hex("#120c16"),
                elevated: hex("#1a1121"),
                overlay: hex("#23162b"),
                text: hex("#faf2f6"),
                subtext: hex("#a891a2"),
                muted: hex("#857080"),
                accent: hex("#f472b6"),
                danger: hex("#fb7185"),
            },
            "violet" => Self {
                slug: "violet".into(),
                name: "Obsidian Violet".into(),
                bg: hex("#05040b"),
                surface: hex("#0d0a18"),
                elevated: hex("#141024"),
                overlay: hex("#1c1532"),
                text: hex("#f4f0fc"),
                subtext: hex("#9a8eb8"),
                muted: hex("#7a6e99"),
                accent: hex("#a855f7"),
                danger: hex("#fb7185"),
            },
            "crimson" => Self {
                slug: "crimson".into(),
                name: "Obsidian Crimson".into(),
                bg: hex("#060407"),
                surface: hex("#100a0f"),
                elevated: hex("#180f16"),
                overlay: hex("#21141e"),
                text: hex("#f7eef0"),
                subtext: hex("#a68f9a"),
                muted: hex("#826b76"),
                accent: hex("#ff2e63"),
                danger: hex("#ff2e63"),
            },
            "emerald" => Self {
                slug: "emerald".into(),
                name: "Obsidian Emerald".into(),
                bg: hex("#040806"),
                surface: hex("#09110e"),
                elevated: hex("#0e1a15"),
                overlay: hex("#13241c"),
                text: hex("#edf7f1"),
                subtext: hex("#8ba697"),
                muted: hex("#6b8777"),
                accent: hex("#22c55e"),
                danger: hex("#fb7185"),
            },
            _ => Self {
                slug: "mono".into(),
                name: "Obsidian Mono".into(),
                bg: hex("#050507"),
                surface: hex("#0c0c10"),
                elevated: hex("#14141a"),
                overlay: hex("#1e1e24"),
                text: hex("#e4e4e7"),
                subtext: hex("#94949e"),
                muted: hex("#71717a"),
                accent: hex("#ffffff"),
                danger: hex("#fb7185"),
            },
        }
    }

    /// Advances to the next built-in Obsidian preset cleanly for live palette previews.
    pub fn next_preset(&self) -> Self {
        let idx = PRESET_ORDER
            .iter()
            .position(|&s| s == self.slug)
            .map_or(0, |i| (i + 1) % PRESET_ORDER.len());
        Self::preset(PRESET_ORDER[idx])
    }

    #[inline]
    pub fn hairline(&self) -> Color {
        self.text.alpha(0.08)
    }

    #[inline]
    pub fn border(&self) -> Color {
        self.text.alpha(0.11)
    }

    #[inline]
    pub fn hover_bg(&self) -> Color {
        self.text.alpha(0.06)
    }

    #[inline]
    pub fn track_bg(&self) -> Color {
        self.text.alpha(0.13)
    }

    fn from_desktop_json() -> Option<Self> {
        let path = desktop_theme_path()?;
        let raw = std::fs::read_to_string(path).ok()?;
        let parsed: DesktopThemeJson = serde_json::from_str(&raw).ok()?;
        let c = parsed.colors?;
        let bg = parse_hex_opt(c.background.as_deref())?;
        let surface = parse_hex_opt(c.surface.as_deref())?;
        let overlay = parse_hex_opt(c.overlay.as_deref())?;
        let text = parse_hex_opt(c.text.as_deref())?;
        let subtext = parse_hex_opt(c.subtext.as_deref()).unwrap_or_else(|| text.alpha(0.65));
        let muted = parse_hex_opt(c.muted.as_deref()).unwrap_or_else(|| text.alpha(0.42));
        let accent = parse_hex_opt(c.accent.as_deref()).unwrap_or(text);
        let danger = parse_hex_opt(c.red.as_deref()).unwrap_or_else(|| hex("#fb7185"));
        let elevated = surface.mix(overlay, 0.5);

        Some(Self {
            slug: parsed.slug.unwrap_or_else(|| "desktop".into()),
            name: parsed.name.unwrap_or_else(|| "Desktop".into()),
            bg,
            surface,
            elevated,
            overlay,
            text,
            subtext,
            muted,
            accent,
            danger,
        })
    }
}

fn desktop_theme_path() -> Option<PathBuf> {
    if let Ok(xdg) = std::env::var("XDG_STATE_HOME")
        && !xdg.is_empty()
    {
        return Some(PathBuf::from(xdg).join("desktop-theme/theme.json"));
    }
    let home = std::env::var("HOME").ok()?;
    Some(PathBuf::from(home).join(".local/state/desktop-theme/theme.json"))
}

fn parse_hex_opt(code: Option<&str>) -> Option<Color> {
    code.and_then(rune::hex)
}
