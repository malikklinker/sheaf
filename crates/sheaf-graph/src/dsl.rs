//! Hand-written lexer, recursive-descent parser, and canonical formatter for `.sheaf` DSL files.
//!
//! Grammar overview:
//! ```text
//! scene 1280x720 @ 60fps, duration 6s
//!
//! sep = anim(0.15 -> 0.45, 0s..6s, ease: cubic_in_out)
//! field = shader("shaders/interference.wgsl", separation: sep, freq: 20.0)
//! out = composite(field, glow: add @ 0.8)
//! ```

use crate::curve::{CurveKey, FCurve, HandleMode, Interp, Track, TrackId, TrackKind};
use crate::ir::{
    AudioClip, BlendMode, CompositeLayer, ExecutionMode, Graph, Node, NodeId, NodeKind,
    SceneConfig, Span, TextAlign,
};
use crate::param::{Easing, Keyframe, ParamExpr, ParamValue};
use crate::time::FrameRate;
use std::collections::{BTreeMap, HashMap};
use std::fmt::Write;
use thiserror::Error;

/// Parse error with 1-based line and column coordinates.
#[derive(Debug, Error, Clone, PartialEq, Eq)]
#[error("{span}: {message}")]
pub struct DslError {
    pub span: Span,
    pub message: String,
}

impl DslError {
    fn new(span: Span, message: impl Into<String>) -> Self {
        Self {
            span,
            message: message.into(),
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
enum TokenKind {
    Ident(String),
    Str(String),
    Number(f64, bool), // (value, has_decimal_or_exp)
    UintLit(u32),
    At,
    Colon,
    Comma,
    Eq,
    Slash,
    LParen,
    RParen,
    LBracket,
    RBracket,
    Arrow,
    DotDot,
    Newline,
    Eof,
}

#[derive(Debug, Clone)]
struct Token {
    kind: TokenKind,
    span: Span,
}

struct Lexer<'a> {
    bytes: &'a [u8],
    src: &'a str,
    pos: usize,
    line: usize,
    col: usize,
}

impl<'a> Lexer<'a> {
    fn new(src: &'a str) -> Self {
        Self {
            bytes: src.as_bytes(),
            src,
            pos: 0,
            line: 1,
            col: 1,
        }
    }

    fn span(&self) -> Span {
        Span {
            line: self.line,
            col: self.col,
        }
    }

    fn peek(&self) -> Option<u8> {
        self.bytes.get(self.pos).copied()
    }

    fn peek_next(&self) -> Option<u8> {
        self.bytes.get(self.pos + 1).copied()
    }

    fn bump(&mut self) -> Option<u8> {
        let b = self.bytes.get(self.pos).copied()?;
        self.pos += 1;
        if b == b'\n' {
            self.line += 1;
            self.col = 1;
        } else {
            self.col += 1;
        }
        Some(b)
    }

    fn tokenize(mut self) -> Result<Vec<Token>, DslError> {
        let mut tokens = Vec::new();
        while let Some(b) = self.peek() {
            match b {
                b' ' | b'\t' | b'\r' => {
                    self.bump();
                }
                b'#' => {
                    while let Some(c) = self.peek() {
                        if c == b'\n' {
                            break;
                        }
                        self.bump();
                    }
                }
                b'\n' => {
                    let span = self.span();
                    self.bump();
                    if !matches!(
                        tokens.last().map(|t: &Token| &t.kind),
                        Some(TokenKind::Newline)
                    ) {
                        tokens.push(Token {
                            kind: TokenKind::Newline,
                            span,
                        });
                    }
                }
                b'@' => {
                    let span = self.span();
                    self.bump();
                    tokens.push(Token {
                        kind: TokenKind::At,
                        span,
                    });
                }
                b':' => {
                    let span = self.span();
                    self.bump();
                    tokens.push(Token {
                        kind: TokenKind::Colon,
                        span,
                    });
                }
                b',' => {
                    let span = self.span();
                    self.bump();
                    tokens.push(Token {
                        kind: TokenKind::Comma,
                        span,
                    });
                }
                b'=' => {
                    let span = self.span();
                    self.bump();
                    tokens.push(Token {
                        kind: TokenKind::Eq,
                        span,
                    });
                }
                b'/' => {
                    let span = self.span();
                    self.bump();
                    tokens.push(Token {
                        kind: TokenKind::Slash,
                        span,
                    });
                }
                b'(' => {
                    let span = self.span();
                    self.bump();
                    tokens.push(Token {
                        kind: TokenKind::LParen,
                        span,
                    });
                }
                b')' => {
                    let span = self.span();
                    self.bump();
                    tokens.push(Token {
                        kind: TokenKind::RParen,
                        span,
                    });
                }
                b'[' => {
                    let span = self.span();
                    self.bump();
                    tokens.push(Token {
                        kind: TokenKind::LBracket,
                        span,
                    });
                }
                b']' => {
                    let span = self.span();
                    self.bump();
                    tokens.push(Token {
                        kind: TokenKind::RBracket,
                        span,
                    });
                }
                b'-' if self.peek_next() == Some(b'>') => {
                    let span = self.span();
                    self.bump();
                    self.bump();
                    tokens.push(Token {
                        kind: TokenKind::Arrow,
                        span,
                    });
                }
                b'.' if self.peek_next() == Some(b'.') => {
                    let span = self.span();
                    self.bump();
                    self.bump();
                    tokens.push(Token {
                        kind: TokenKind::DotDot,
                        span,
                    });
                }
                b'"' => {
                    tokens.push(self.lex_string()?);
                }
                b'0'..=b'9' | b'-'
                    if b.is_ascii_digit()
                        || self.peek_next().is_some_and(|c| c.is_ascii_digit()) =>
                {
                    tokens.push(self.lex_number_or_dims()?);
                }
                c if is_ident_start(c) => {
                    let span = self.span();
                    let start = self.pos;
                    while let Some(ch) = self.peek() {
                        if is_ident_continue(ch) {
                            self.bump();
                        } else {
                            break;
                        }
                    }
                    let ident = self.src[start..self.pos].to_string();
                    tokens.push(Token {
                        kind: TokenKind::Ident(ident),
                        span,
                    });
                }
                other => {
                    return Err(DslError::new(
                        self.span(),
                        format!("unexpected character `{}`", other as char),
                    ));
                }
            }
        }
        tokens.push(Token {
            kind: TokenKind::Eof,
            span: self.span(),
        });
        Ok(tokens)
    }

    fn lex_string(&mut self) -> Result<Token, DslError> {
        let span = self.span();
        self.bump(); // opening "
        let mut raw = Vec::new();
        while let Some(b) = self.bump() {
            match b {
                b'"' => {
                    let out = String::from_utf8(raw)
                        .map_err(|_| DslError::new(span, "invalid UTF-8 in string literal"))?;
                    return Ok(Token {
                        kind: TokenKind::Str(out),
                        span,
                    });
                }
                b'\\' => {
                    let esc = self
                        .bump()
                        .ok_or_else(|| DslError::new(span, "unterminated escape in string"))?;
                    match esc {
                        b'"' => raw.push(b'"'),
                        b'\\' => raw.push(b'\\'),
                        b'n' => raw.push(b'\n'),
                        b't' => raw.push(b'\t'),
                        _ => {
                            return Err(DslError::new(
                                span,
                                format!("unsupported escape `\\{}`", esc as char),
                            ));
                        }
                    }
                }
                b'\n' => return Err(DslError::new(span, "unterminated string literal")),
                other => raw.push(other),
            }
        }
        Err(DslError::new(span, "unterminated string literal"))
    }

    fn lex_number_or_dims(&mut self) -> Result<Token, DslError> {
        let span = self.span();
        let start = self.pos;
        if self.peek() == Some(b'-') {
            self.bump();
        }
        while let Some(c) = self.peek() {
            if c.is_ascii_digit() {
                self.bump();
            } else {
                break;
            }
        }
        let mut has_dot = false;
        // Do not consume `.` if it starts a `..` range operator.
        if self.peek() == Some(b'.') && self.peek_next() != Some(b'.') {
            has_dot = true;
            self.bump();
            while let Some(c) = self.peek() {
                if c.is_ascii_digit() {
                    self.bump();
                } else {
                    break;
                }
            }
        }
        let raw = &self.src[start..self.pos];
        if !has_dot && self.peek() == Some(b'u') && !raw.starts_with('-') {
            self.bump();
            let val = raw
                .parse::<u32>()
                .map_err(|_| DslError::new(span, format!("invalid u32 literal `{raw}u`")))?;
            return Ok(Token {
                kind: TokenKind::UintLit(val),
                span,
            });
        }
        let val = raw
            .parse::<f64>()
            .map_err(|_| DslError::new(span, format!("invalid number `{raw}`")))?;
        Ok(Token {
            kind: TokenKind::Number(val, has_dot),
            span,
        })
    }
}

fn is_ident_start(b: u8) -> bool {
    b.is_ascii_alphabetic() || b == b'_'
}

fn is_ident_continue(b: u8) -> bool {
    b.is_ascii_alphanumeric() || b == b'_'
}

struct Parser {
    tokens: Vec<Token>,
    idx: usize,
    tracks: BTreeMap<TrackId, Track>,
    signals: HashMap<String, ParamExpr>,
    audio: Vec<AudioClip>,
    nodes: Vec<Node>,
    node_names: HashMap<String, ()>,
    pending_feedback_refs: Vec<(String, Span)>,
}

impl Parser {
    fn new(tokens: Vec<Token>) -> Self {
        Self {
            tokens,
            idx: 0,
            tracks: BTreeMap::new(),
            signals: HashMap::new(),
            audio: Vec::new(),
            nodes: Vec::new(),
            node_names: HashMap::new(),
            pending_feedback_refs: Vec::new(),
        }
    }

    fn cur(&self) -> &Token {
        &self.tokens[self.idx]
    }

    fn peek_kind(&self, offset: usize) -> Option<&TokenKind> {
        self.tokens.get(self.idx + offset).map(|t| &t.kind)
    }

    fn bump(&mut self) -> Token {
        let tok = self.tokens[self.idx].clone();
        if self.idx + 1 < self.tokens.len() {
            self.idx += 1;
        }
        tok
    }

    fn skip_newlines(&mut self) {
        while matches!(self.cur().kind, TokenKind::Newline) {
            self.bump();
        }
    }

    fn expect_ident(&mut self, expected: &str) -> Result<Span, DslError> {
        let tok = self.cur().clone();
        match &tok.kind {
            TokenKind::Ident(s) if s == expected => {
                self.bump();
                Ok(tok.span)
            }
            _ => Err(DslError::new(
                tok.span,
                format!("expected `{expected}`, found {:?}", tok.kind),
            )),
        }
    }

    fn take_ident(&mut self) -> Result<(String, Span), DslError> {
        let tok = self.cur().clone();
        match tok.kind {
            TokenKind::Ident(s) => {
                self.bump();
                Ok((s, tok.span))
            }
            _ => Err(DslError::new(
                tok.span,
                format!("expected identifier, found {:?}", tok.kind),
            )),
        }
    }

    fn take_string(&mut self) -> Result<(String, Span), DslError> {
        let tok = self.cur().clone();
        match tok.kind {
            TokenKind::Str(s) => {
                self.bump();
                Ok((s, tok.span))
            }
            _ => Err(DslError::new(
                tok.span,
                format!("expected string literal, found {:?}", tok.kind),
            )),
        }
    }

    fn expect_kind(&mut self, want: TokenKind, label: &str) -> Result<Span, DslError> {
        let tok = self.cur().clone();
        if tok.kind == want {
            self.bump();
            Ok(tok.span)
        } else {
            Err(DslError::new(
                tok.span,
                format!("expected {label}, found {:?}", tok.kind),
            ))
        }
    }

    fn parse_graph(mut self) -> Result<Graph, DslError> {
        self.skip_newlines();
        let scene = if matches!(&self.cur().kind, TokenKind::Ident(s) if s == "scene") {
            self.parse_scene_header()?
        } else {
            return Err(DslError::new(
                self.cur().span,
                "expected `scene <width>x<height> @ <fps>fps, duration <secs>s` header",
            ));
        };

        loop {
            self.skip_newlines();
            if matches!(self.cur().kind, TokenKind::Eof) {
                break;
            }
            if matches!(&self.cur().kind, TokenKind::Ident(s) if s == "audio")
                && matches!(self.peek_kind(1), Some(TokenKind::LParen))
            {
                self.bump();
                let clip_id = format!("audio_{}", self.audio.len());
                let clip = self.parse_audio(clip_id)?;
                self.audio.push(clip);
            } else {
                self.parse_assignment()?;
            }
        }

        for (name, span) in &self.pending_feedback_refs {
            if !self.node_names.contains_key(name) {
                return Err(DslError::new(
                    *span,
                    format!("unknown feedback source node `{name}`"),
                ));
            }
        }

        let output =
            self.nodes.last().map(|n| n.id.clone()).ok_or_else(|| {
                DslError::new(self.cur().span, "graph must define at least one node")
            })?;

        Ok(Graph {
            signals: None,
            scene,
            tracks: self.tracks,
            audio: self.audio,
            nodes: self.nodes,
            output,
        })
    }

    fn parse_scene_header(&mut self) -> Result<SceneConfig, DslError> {
        self.expect_ident("scene")?;
        let (width, _) = self.take_u32()?;
        let (x_part, x_span) = self.take_ident()?;
        let height_str = x_part.strip_prefix('x').ok_or_else(|| {
            DslError::new(x_span, "expected `<width>x<height>` (e.g. `1280x720`)")
        })?;
        let height: u32 = height_str
            .parse()
            .map_err(|_| DslError::new(x_span, format!("invalid height in `{width}{x_part}`")))?;

        self.expect_kind(TokenKind::At, "`@`")?;
        let fps = self.parse_fps()?;
        self.expect_kind(TokenKind::Comma, "`,`")?;
        self.expect_ident("duration")?;
        let duration = self.parse_seconds()?;

        let mut mode = ExecutionMode::Timeline;
        if matches!(self.cur().kind, TokenKind::Comma) {
            self.bump();
            self.expect_ident("mode")?;
            let (m_name, m_span) = self.take_ident()?;
            mode = match m_name.as_str() {
                "timeline" => ExecutionMode::Timeline,
                "stateful" => ExecutionMode::Stateful,
                _ => {
                    return Err(DslError::new(
                        m_span,
                        format!(
                            "unknown execution mode `{m_name}`; expected `timeline` or `stateful`"
                        ),
                    ));
                }
            };
        }

        Ok(SceneConfig {
            width,
            height,
            fps,
            duration,
            mode,
        })
    }

    fn parse_fps(&mut self) -> Result<FrameRate, DslError> {
        let span = self.cur().span;
        let (num, _) = self.take_u32()?;
        let den = if matches!(self.cur().kind, TokenKind::Slash) {
            self.bump();
            let (d, _) = self.take_u32()?;
            d
        } else {
            1
        };
        if matches!(self.cur().kind, TokenKind::Ident(ref s) if s == "fps") {
            self.bump();
            FrameRate::new(num, den).map_err(|e| DslError::new(span, e.to_string()))
        } else {
            Err(DslError::new(
                span,
                "expected `<fps>fps` (e.g. `60fps` or `30000/1001fps`)",
            ))
        }
    }

    fn parse_seconds(&mut self) -> Result<f64, DslError> {
        let span = self.cur().span;
        let val = self.take_f64()?;
        let (unit, unit_span) = self.take_ident()?;
        if unit != "s" {
            return Err(DslError::new(unit_span, "expected seconds suffix `s`"));
        }
        if !val.is_finite() {
            return Err(DslError::new(span, "time value must be finite"));
        }
        Ok(val)
    }

    fn take_u32(&mut self) -> Result<(u32, Span), DslError> {
        let tok = self.cur().clone();
        match tok.kind {
            TokenKind::Number(v, false) if v >= 0.0 && v <= f64::from(u32::MAX) => {
                self.bump();
                Ok((v as u32, tok.span))
            }
            _ => Err(DslError::new(
                tok.span,
                format!("expected non-negative integer, found {:?}", tok.kind),
            )),
        }
    }

    fn take_f64(&mut self) -> Result<f64, DslError> {
        let tok = self.cur().clone();
        match tok.kind {
            TokenKind::Number(v, _) => {
                self.bump();
                Ok(v)
            }
            _ => Err(DslError::new(
                tok.span,
                format!("expected number, found {:?}", tok.kind),
            )),
        }
    }

    fn parse_assignment(&mut self) -> Result<(), DslError> {
        let (name, span) = self.take_ident()?;
        self.expect_kind(TokenKind::Eq, "`=`")?;
        let (ctor, ctor_span) = self.take_ident()?;

        match ctor.as_str() {
            "anim" => {
                let expr = self.parse_anim()?;
                self.register_signal(name, expr, span)?;
            }
            "keyframes" => {
                let expr = self.parse_keyframes()?;
                self.register_signal(name, expr, span)?;
            }
            "curve" => {
                let curve = self.parse_curve()?;
                self.register_track(name, TrackKind::Curve(curve), span)?;
            }
            "shader" => {
                let kind = self.parse_shader()?;
                self.register_node(name, kind, span)?;
            }
            "composite" => {
                let kind = self.parse_composite()?;
                self.register_node(name, kind, span)?;
            }
            "audio" => {
                let clip = self.parse_audio(name)?;
                self.audio.push(clip);
            }
            "text" => {
                let kind = self.parse_text()?;
                self.register_node(name, kind, span)?;
            }
            "typst" => {
                let kind = self.parse_typst()?;
                self.register_node(name, kind, span)?;
            }
            "overlay" => {
                let kind = self.parse_overlay()?;
                self.register_node(name, kind, span)?;
            }
            "feedback" => {
                let kind = self.parse_feedback()?;
                self.register_node(name, kind, span)?;
            }
            "switch" => {
                let kind = self.parse_switch()?;
                self.register_node(name, kind, span)?;
            }
            other => {
                return Err(DslError::new(
                    ctor_span,
                    format!(
                        "unknown constructor `{other}`; expected `anim`, `keyframes`, `curve`, `audio`, `shader`, `composite`, `text`, `typst`, `overlay`, `feedback`, or `switch`"
                    ),
                ));
            }
        }
        Ok(())
    }

    fn register_track(
        &mut self,
        name: String,
        kind: TrackKind,
        span: Span,
    ) -> Result<(), DslError> {
        let tid = TrackId(name.clone());
        if self.signals.contains_key(&name)
            || self.node_names.contains_key(&name)
            || self.tracks.contains_key(&tid)
        {
            return Err(DslError::new(
                span,
                format!("duplicate identifier `{name}`"),
            ));
        }
        self.tracks.insert(
            tid.clone(),
            Track {
                id: tid.clone(),
                kind,
            },
        );
        self.signals.insert(name, ParamExpr::Track(tid));
        Ok(())
    }

    fn register_signal(
        &mut self,
        name: String,
        expr: ParamExpr,
        span: Span,
    ) -> Result<(), DslError> {
        let tid = TrackId(name.clone());
        if self.signals.contains_key(&name)
            || self.node_names.contains_key(&name)
            || self.tracks.contains_key(&tid)
        {
            return Err(DslError::new(
                span,
                format!("duplicate identifier `{name}`"),
            ));
        }
        if let Some(curve) = FCurve::from_param_expr(&expr) {
            self.tracks.insert(
                tid.clone(),
                Track {
                    id: tid.clone(),
                    kind: TrackKind::Curve(curve),
                },
            );
            self.signals.insert(name, ParamExpr::Track(tid));
        } else {
            self.signals.insert(name, expr);
        }
        Ok(())
    }

    fn register_node(&mut self, name: String, kind: NodeKind, span: Span) -> Result<(), DslError> {
        if self.signals.contains_key(&name) || self.node_names.contains_key(&name) {
            return Err(DslError::new(
                span,
                format!("duplicate identifier `{name}`"),
            ));
        }
        self.node_names.insert(name.clone(), ());
        self.nodes.push(Node {
            id: NodeId(name),
            kind,
            span: Some(span),
        });
        Ok(())
    }

    fn parse_anim(&mut self) -> Result<ParamExpr, DslError> {
        self.expect_kind(TokenKind::LParen, "`(`")?;
        self.skip_newlines();
        let from = self.parse_param_value()?;
        self.expect_kind(TokenKind::Arrow, "`->`")?;
        let to = self.parse_param_value()?;
        self.expect_kind(TokenKind::Comma, "`,`")?;
        self.skip_newlines();
        let start = self.parse_seconds()?;
        self.expect_kind(TokenKind::DotDot, "`..`")?;
        let end = self.parse_seconds()?;
        let mut ease = Easing::Linear;
        self.skip_newlines();
        if matches!(self.cur().kind, TokenKind::Comma) {
            self.bump();
            self.skip_newlines();
            if !matches!(self.cur().kind, TokenKind::RParen) {
                self.expect_ident("ease")?;
                self.expect_kind(TokenKind::Colon, "`:`")?;
                ease = self.parse_easing()?;
            }
        }
        self.skip_newlines();
        self.expect_kind(TokenKind::RParen, "`)`")?;
        Ok(ParamExpr::Anim {
            from,
            to,
            start,
            end,
            ease,
        })
    }

    fn parse_keyframes(&mut self) -> Result<ParamExpr, DslError> {
        self.expect_kind(TokenKind::LParen, "`(`")?;
        let mut frames = Vec::new();
        loop {
            self.skip_newlines();
            if matches!(self.cur().kind, TokenKind::RParen) {
                self.bump();
                break;
            }
            let time = self.parse_seconds()?;
            self.expect_kind(TokenKind::Colon, "`:`")?;
            let value = self.parse_param_value()?;
            let ease = if matches!(&self.cur().kind, TokenKind::Ident(s) if s == "ease") {
                self.bump();
                self.parse_easing()?
            } else {
                Easing::Linear
            };
            frames.push(Keyframe { time, value, ease });
            self.skip_newlines();
            if matches!(self.cur().kind, TokenKind::Comma) {
                self.bump();
            } else {
                self.skip_newlines();
                self.expect_kind(TokenKind::RParen, "`)` or `,`")?;
                break;
            }
        }
        Ok(ParamExpr::Keyframes(frames))
    }

    fn parse_curve(&mut self) -> Result<FCurve, DslError> {
        self.expect_kind(TokenKind::LParen, "`(`")?;
        let mut keys = Vec::new();
        loop {
            self.skip_newlines();
            if matches!(self.cur().kind, TokenKind::RParen) {
                self.bump();
                break;
            }
            let time = self.parse_seconds()?;
            self.expect_kind(TokenKind::Colon, "`:`")?;
            let value = self.take_f64()? as f32;
            let mut key = CurveKey::new(time, value);

            if let TokenKind::Ident(mode_name) = &self.cur().kind {
                let mode_name = mode_name.clone();
                let mode_span = self.cur().span;
                match mode_name.as_str() {
                    "linear" => {
                        self.bump();
                        key.interp = Interp::Linear;
                        key.handle_mode = HandleMode::Vector;
                    }
                    "hold" => {
                        self.bump();
                        key.interp = Interp::Hold;
                        key.handle_mode = HandleMode::Vector;
                    }
                    "auto" | "vector" | "ease_in" | "ease_out" | "ease_in_out" => {
                        self.bump();
                        key.interp = Interp::Bezier;
                        key.handle_mode = HandleMode::parse_name(&mode_name).unwrap_or_default();
                    }
                    "aligned" | "free" => {
                        self.bump();
                        key.interp = Interp::Bezier;
                        key.handle_mode = if mode_name == "free" {
                            HandleMode::Free
                        } else {
                            HandleMode::Aligned
                        };
                        if matches!(self.cur().kind, TokenKind::LParen) {
                            self.parse_curve_handles(&mut key)?;
                        }
                    }
                    _ => {
                        return Err(DslError::new(
                            mode_span,
                            format!(
                                "unknown curve key mode `{mode_name}`; expected `auto`, `linear`, `hold`, `vector`, `ease_in`, `ease_out`, `ease_in_out`, `aligned(...)`, or `free(...)`"
                            ),
                        ));
                    }
                }
            }

            keys.push(key);
            self.skip_newlines();
            if matches!(self.cur().kind, TokenKind::Comma) {
                self.bump();
            } else {
                self.skip_newlines();
                self.expect_kind(TokenKind::RParen, "`)` or `,`")?;
                break;
            }
        }
        Ok(FCurve::new(keys))
    }

    fn parse_curve_handles(&mut self, key: &mut CurveKey) -> Result<(), DslError> {
        self.expect_kind(TokenKind::LParen, "`(`")?;
        loop {
            self.skip_newlines();
            if matches!(self.cur().kind, TokenKind::RParen) {
                self.bump();
                break;
            }
            let (side, side_span) = self.take_ident()?;
            self.expect_kind(TokenKind::Colon, "`:`")?;
            let vec2_val = self.parse_handle_vec2()?;
            match side.as_str() {
                "in" => key.in_handle = vec2_val,
                "out" => key.out_handle = vec2_val,
                _ => {
                    return Err(DslError::new(
                        side_span,
                        format!("expected `in` or `out` handle, found `{side}`"),
                    ));
                }
            }
            self.skip_newlines();
            if matches!(self.cur().kind, TokenKind::Comma) {
                self.bump();
            } else {
                self.skip_newlines();
                self.expect_kind(TokenKind::RParen, "`)` or `,`")?;
                break;
            }
        }
        Ok(())
    }

    fn parse_handle_vec2(&mut self) -> Result<[f32; 2], DslError> {
        self.expect_kind(TokenKind::LBracket, "`[`")?;
        let dt = self.take_f64()? as f32;
        self.expect_kind(TokenKind::Comma, "`,`")?;
        let dv = self.take_f64()? as f32;
        self.expect_kind(TokenKind::RBracket, "`]`")?;
        Ok([dt, dv])
    }

    fn parse_shader(&mut self) -> Result<NodeKind, DslError> {
        self.expect_kind(TokenKind::LParen, "`(`")?;
        self.skip_newlines();
        let (path, _) = self.take_string()?;
        let mut entry = None;
        let mut inputs = BTreeMap::new();
        let mut params = BTreeMap::new();

        loop {
            self.skip_newlines();
            match self.cur().kind {
                TokenKind::Comma => {
                    self.bump();
                    self.skip_newlines();
                    if matches!(self.cur().kind, TokenKind::RParen) {
                        self.bump();
                        break;
                    }
                    let (key, key_span) = self.take_ident()?;
                    self.expect_kind(TokenKind::Colon, "`:`")?;
                    if key == "entry" {
                        let (fn_name, _) = self.take_string()?;
                        entry = Some(fn_name);
                    } else if let TokenKind::Ident(ref ident) = self.cur().kind {
                        let ident = ident.clone();
                        let ident_span = self.cur().span;
                        if ident == "anim" && self.peek_kind(1) == Some(&TokenKind::LParen) {
                            self.bump();
                            params.insert(key, self.parse_anim()?);
                        } else if ident == "keyframes"
                            && self.peek_kind(1) == Some(&TokenKind::LParen)
                        {
                            self.bump();
                            params.insert(key, self.parse_keyframes()?);
                        } else if ident == "true" || ident == "false" {
                            let val = self.parse_param_value()?;
                            params.insert(key, ParamExpr::Const(val));
                        } else if let Some(sig) = self.signals.get(&ident).cloned() {
                            self.bump();
                            params.insert(key, sig);
                        } else if self.node_names.contains_key(&ident) {
                            self.bump();
                            inputs.insert(key, NodeId(ident));
                        } else {
                            return Err(DslError::new(
                                ident_span,
                                format!(
                                    "unknown node or parameter `{ident}` for shader argument `{key}`"
                                ),
                            ));
                        }
                    } else {
                        let val = self.parse_param_value().map_err(|e| {
                            DslError::new(key_span, format!("invalid value for `{key}`: {e}"))
                        })?;
                        params.insert(key, ParamExpr::Const(val));
                    }
                }
                TokenKind::RParen => {
                    self.bump();
                    break;
                }
                _ => {
                    return Err(DslError::new(
                        self.cur().span,
                        "expected `,` or `)` in shader(...) call",
                    ));
                }
            }
        }

        Ok(NodeKind::Shader {
            path,
            entry,
            inputs,
            params,
        })
    }

    fn parse_composite(&mut self) -> Result<NodeKind, DslError> {
        self.expect_kind(TokenKind::LParen, "`(`")?;
        self.skip_newlines();
        let (base_name, base_span) = self.take_ident()?;
        if !self.node_names.contains_key(&base_name) {
            return Err(DslError::new(
                base_span,
                format!("unknown base node `{base_name}`"),
            ));
        }
        let base = NodeId(base_name);
        let mut layers = Vec::new();

        loop {
            self.skip_newlines();
            match self.cur().kind {
                TokenKind::Comma => {
                    self.bump();
                    self.skip_newlines();
                    if matches!(self.cur().kind, TokenKind::RParen) {
                        self.bump();
                        break;
                    }
                    let (src_name, src_span) = self.take_ident()?;
                    if !self.node_names.contains_key(&src_name) {
                        return Err(DslError::new(
                            src_span,
                            format!("unknown composite layer node `{src_name}`"),
                        ));
                    }
                    self.expect_kind(TokenKind::Colon, "`:`")?;
                    let (blend_name, blend_span) = self.take_ident()?;
                    let blend = BlendMode::parse_name(&blend_name).ok_or_else(|| {
                        DslError::new(
                            blend_span,
                            format!("unknown blend mode `{blend_name}` (expected over|add|multiply|screen)"),
                        )
                    })?;
                    let opacity = if matches!(self.cur().kind, TokenKind::At) {
                        self.bump();
                        self.parse_param_expr_value()?
                    } else {
                        ParamExpr::Const(ParamValue::Float(1.0))
                    };
                    layers.push(CompositeLayer {
                        source: NodeId(src_name),
                        blend,
                        opacity,
                    });
                }
                TokenKind::RParen => {
                    self.bump();
                    break;
                }
                _ => {
                    return Err(DslError::new(
                        self.cur().span,
                        "expected `,` or `)` in composite(...) call",
                    ));
                }
            }
        }

        Ok(NodeKind::Composite { base, layers })
    }

    fn parse_text(&mut self) -> Result<NodeKind, DslError> {
        self.expect_kind(TokenKind::LParen, "`(`")?;
        self.skip_newlines();
        let (content, _) = self.take_string()?;
        let mut size = ParamExpr::Const(ParamValue::Float(48.0));
        let mut pos = ParamExpr::Const(ParamValue::Vec2([0.05, 0.05]));
        let mut color = ParamExpr::Const(ParamValue::Vec4([1.0, 1.0, 1.0, 1.0]));
        let mut opacity = ParamExpr::Const(ParamValue::Float(1.0));
        let mut align = TextAlign::Left;
        let mut reveal = ParamExpr::Const(ParamValue::Float(1.0));
        let mut font = None;

        loop {
            self.skip_newlines();
            match self.cur().kind {
                TokenKind::Comma => {
                    self.bump();
                    self.skip_newlines();
                    if matches!(self.cur().kind, TokenKind::RParen) {
                        self.bump();
                        break;
                    }
                    let (key, key_span) = self.take_ident()?;
                    self.expect_kind(TokenKind::Colon, "`:`")?;
                    match key.as_str() {
                        "align" => align = self.parse_text_align()?,
                        "font" => {
                            let (f, _) = self.take_string()?;
                            font = Some(f);
                        }
                        _ => {
                            let val = self.parse_param_expr_value()?;
                            match key.as_str() {
                                "size" => size = val,
                                "pos" => pos = val,
                                "color" => color = val,
                                "opacity" => opacity = val,
                                "reveal" => reveal = val,
                                other => {
                                    return Err(DslError::new(
                                        key_span,
                                        format!("unknown text(...) argument `{other}`"),
                                    ));
                                }
                            }
                        }
                    }
                }
                TokenKind::RParen => {
                    self.bump();
                    break;
                }
                _ => {
                    return Err(DslError::new(
                        self.cur().span,
                        "expected `,` or `)` in text(...) call",
                    ));
                }
            }
        }

        Ok(NodeKind::Text {
            content,
            size,
            pos,
            color,
            opacity,
            align,
            reveal,
            font,
        })
    }

    fn parse_typst(&mut self) -> Result<NodeKind, DslError> {
        self.expect_kind(TokenKind::LParen, "`(`")?;
        self.skip_newlines();
        let (source, _) = self.take_string()?;
        let mut ppi = 288.0_f32;
        let mut pos = ParamExpr::Const(ParamValue::Vec2([0.5, 0.5]));
        let mut scale = ParamExpr::Const(ParamValue::Float(1.0));
        let mut opacity = ParamExpr::Const(ParamValue::Float(1.0));
        let mut align = TextAlign::Left;
        let mut reveal = ParamExpr::Const(ParamValue::Float(1.0));

        loop {
            self.skip_newlines();
            match self.cur().kind {
                TokenKind::Comma => {
                    self.bump();
                    self.skip_newlines();
                    if matches!(self.cur().kind, TokenKind::RParen) {
                        self.bump();
                        break;
                    }
                    let (key, key_span) = self.take_ident()?;
                    self.expect_kind(TokenKind::Colon, "`:`")?;
                    match key.as_str() {
                        "align" => align = self.parse_text_align()?,
                        "ppi" => {
                            let val = self.parse_param_value()?;
                            ppi = match val {
                                ParamValue::Float(f) => f,
                                ParamValue::Int(i) => i as f32,
                                _ => {
                                    return Err(DslError::new(
                                        key_span,
                                        "expected numeric `ppi` in typst(...)",
                                    ));
                                }
                            };
                        }
                        _ => {
                            let val = self.parse_param_expr_value()?;
                            match key.as_str() {
                                "pos" => pos = val,
                                "scale" => scale = val,
                                "opacity" => opacity = val,
                                "reveal" => reveal = val,
                                other => {
                                    return Err(DslError::new(
                                        key_span,
                                        format!("unknown typst(...) argument `{other}`"),
                                    ));
                                }
                            }
                        }
                    }
                }
                TokenKind::RParen => {
                    self.bump();
                    break;
                }
                _ => {
                    return Err(DslError::new(
                        self.cur().span,
                        "expected `,` or `)` in typst(...) call",
                    ));
                }
            }
        }

        Ok(NodeKind::Typst {
            source,
            ppi,
            pos,
            scale,
            opacity,
            align,
            reveal,
        })
    }

    fn parse_text_align(&mut self) -> Result<TextAlign, DslError> {
        let (name, span) = self.take_ident()?;
        TextAlign::parse_name(&name).ok_or_else(|| {
            DslError::new(
                span,
                format!("unknown align `{name}`; expected `left`, `center`, or `right`"),
            )
        })
    }

    fn parse_audio(&mut self, default_id: String) -> Result<AudioClip, DslError> {
        self.expect_kind(TokenKind::LParen, "`(`")?;
        self.skip_newlines();
        let (path, _) = self.take_string()?;
        let mut id = default_id;
        let mut start = 0.0_f64;
        let mut offset = 0.0_f64;
        let mut gain = 1.0_f32;

        loop {
            self.skip_newlines();
            match self.cur().kind {
                TokenKind::Comma => {
                    self.bump();
                    self.skip_newlines();
                    if matches!(self.cur().kind, TokenKind::RParen) {
                        self.bump();
                        break;
                    }
                    let (key, key_span) = self.take_ident()?;
                    self.expect_kind(TokenKind::Colon, "`:`")?;
                    match key.as_str() {
                        "id" => {
                            let (s, _) = self.take_string()?;
                            id = s;
                        }
                        "start" => start = self.parse_seconds()?,
                        "offset" => offset = self.parse_seconds()?,
                        "gain" => {
                            let val = self.parse_param_value()?;
                            gain = match val {
                                ParamValue::Float(f) => f,
                                ParamValue::Int(i) => i as f32,
                                _ => {
                                    return Err(DslError::new(
                                        key_span,
                                        "expected numeric `gain` in audio(...)",
                                    ));
                                }
                            };
                        }
                        other => {
                            return Err(DslError::new(
                                key_span,
                                format!("unknown audio(...) argument `{other}`"),
                            ));
                        }
                    }
                }
                TokenKind::RParen => {
                    self.bump();
                    break;
                }
                _ => {
                    return Err(DslError::new(
                        self.cur().span,
                        "expected `,` or `)` in audio(...) call",
                    ));
                }
            }
        }

        Ok(AudioClip {
            id,
            path,
            start,
            offset,
            gain,
        })
    }

    fn parse_overlay(&mut self) -> Result<NodeKind, DslError> {
        self.expect_kind(TokenKind::LParen, "`(`")?;
        self.skip_newlines();
        let (path, _) = self.take_string()?;
        let mut pos = ParamExpr::Const(ParamValue::Vec2([0.0, 0.0]));
        let mut scale = ParamExpr::Const(ParamValue::Float(1.0));
        let mut opacity = ParamExpr::Const(ParamValue::Float(1.0));

        loop {
            self.skip_newlines();
            match self.cur().kind {
                TokenKind::Comma => {
                    self.bump();
                    self.skip_newlines();
                    if matches!(self.cur().kind, TokenKind::RParen) {
                        self.bump();
                        break;
                    }
                    let (key, key_span) = self.take_ident()?;
                    self.expect_kind(TokenKind::Colon, "`:`")?;
                    let val = self.parse_param_expr_value()?;
                    match key.as_str() {
                        "pos" => pos = val,
                        "scale" => scale = val,
                        "opacity" => opacity = val,
                        other => {
                            return Err(DslError::new(
                                key_span,
                                format!("unknown overlay(...) argument `{other}`"),
                            ));
                        }
                    }
                }
                TokenKind::RParen => {
                    self.bump();
                    break;
                }
                _ => {
                    return Err(DslError::new(
                        self.cur().span,
                        "expected `,` or `)` in overlay(...) call",
                    ));
                }
            }
        }

        Ok(NodeKind::Overlay {
            path,
            pos,
            scale,
            opacity,
        })
    }

    fn parse_feedback(&mut self) -> Result<NodeKind, DslError> {
        self.expect_kind(TokenKind::LParen, "`(`")?;
        self.skip_newlines();
        let (src_name, src_span) = self.take_ident()?;
        self.pending_feedback_refs
            .push((src_name.clone(), src_span));
        let source = NodeId(src_name);
        let mut init = None;

        loop {
            self.skip_newlines();
            match self.cur().kind {
                TokenKind::Comma => {
                    self.bump();
                    self.skip_newlines();
                    if matches!(self.cur().kind, TokenKind::RParen) {
                        self.bump();
                        break;
                    }
                    let (key, key_span) = self.take_ident()?;
                    self.expect_kind(TokenKind::Colon, "`:`")?;
                    if key == "init" {
                        let (init_name, init_span) = self.take_ident()?;
                        if !self.node_names.contains_key(&init_name) {
                            return Err(DslError::new(
                                init_span,
                                format!("unknown feedback init node `{init_name}`"),
                            ));
                        }
                        init = Some(NodeId(init_name));
                    } else {
                        return Err(DslError::new(
                            key_span,
                            format!("unknown feedback(...) argument `{key}`"),
                        ));
                    }
                }
                TokenKind::RParen => {
                    self.bump();
                    break;
                }
                _ => {
                    return Err(DslError::new(
                        self.cur().span,
                        "expected `,` or `)` in feedback(...) call",
                    ));
                }
            }
        }

        Ok(NodeKind::Feedback { source, init })
    }

    fn parse_switch(&mut self) -> Result<NodeKind, DslError> {
        self.expect_kind(TokenKind::LParen, "`(`")?;
        self.skip_newlines();
        let selector = self.parse_param_expr_value()?;
        let mut cases = Vec::new();
        let mut default_node: Option<NodeId> = None;

        loop {
            self.skip_newlines();
            match self.cur().kind {
                TokenKind::Comma => {
                    self.bump();
                    self.skip_newlines();
                    if matches!(self.cur().kind, TokenKind::RParen) {
                        self.bump();
                        break;
                    }
                    if matches!(&self.cur().kind, TokenKind::Ident(s) if s == "default")
                        && self.peek_kind(1) == Some(&TokenKind::Colon)
                    {
                        self.bump();
                        self.bump();
                        let (def_name, def_span) = self.take_ident()?;
                        if !self.node_names.contains_key(&def_name) {
                            return Err(DslError::new(
                                def_span,
                                format!("unknown switch default node `{def_name}`"),
                            ));
                        }
                        default_node = Some(NodeId(def_name));
                    } else {
                        let (case_name, case_span) = self.take_ident()?;
                        if !self.node_names.contains_key(&case_name) {
                            return Err(DslError::new(
                                case_span,
                                format!("unknown switch case node `{case_name}`"),
                            ));
                        }
                        cases.push(NodeId(case_name));
                    }
                }
                TokenKind::RParen => {
                    self.bump();
                    break;
                }
                _ => {
                    return Err(DslError::new(
                        self.cur().span,
                        "expected `,` or `)` in switch(...) call",
                    ));
                }
            }
        }

        let default = match (default_node, cases.first()) {
            (Some(d), _) => d,
            (None, Some(first)) => first.clone(),
            (None, None) => {
                return Err(DslError::new(
                    self.cur().span,
                    "switch(...) requires at least one case or `default:` branch",
                ));
            }
        };

        Ok(NodeKind::Switch {
            selector,
            cases,
            default,
        })
    }

    fn parse_param_expr_value(&mut self) -> Result<ParamExpr, DslError> {
        if let TokenKind::Ident(ref ident) = self.cur().kind {
            let ident = ident.clone();
            let span = self.cur().span;
            if ident == "anim" && self.peek_kind(1) == Some(&TokenKind::LParen) {
                self.bump();
                return self.parse_anim();
            }
            if ident == "keyframes" && self.peek_kind(1) == Some(&TokenKind::LParen) {
                self.bump();
                return self.parse_keyframes();
            }
            if ident == "curve" && self.peek_kind(1) == Some(&TokenKind::LParen) {
                self.bump();
                return Ok(ParamExpr::Curve(self.parse_curve()?));
            }
            if let Some(sig) = self.signals.get(&ident).cloned() {
                self.bump();
                return Ok(sig);
            }
            if ident != "true" && ident != "false" {
                return Err(DslError::new(span, format!("unknown signal `{ident}`")));
            }
        }
        Ok(ParamExpr::Const(self.parse_param_value()?))
    }

    fn parse_param_value(&mut self) -> Result<ParamValue, DslError> {
        let tok = self.cur().clone();
        match tok.kind {
            TokenKind::Number(v, _) => {
                self.bump();
                Ok(ParamValue::Float(v as f32))
            }
            TokenKind::UintLit(v) => {
                self.bump();
                Ok(ParamValue::Uint(v))
            }
            TokenKind::Ident(ref s) if s == "true" => {
                self.bump();
                Ok(ParamValue::Bool(true))
            }
            TokenKind::Ident(ref s) if s == "false" => {
                self.bump();
                Ok(ParamValue::Bool(false))
            }
            TokenKind::LBracket => {
                self.bump();
                let mut comps = Vec::new();
                while !matches!(self.cur().kind, TokenKind::RBracket) {
                    comps.push(self.take_f64()? as f32);
                    if matches!(self.cur().kind, TokenKind::Comma) {
                        self.bump();
                    } else {
                        break;
                    }
                }
                self.expect_kind(TokenKind::RBracket, "`]`")?;
                match comps.as_slice() {
                    [x, y] => Ok(ParamValue::Vec2([*x, *y])),
                    [x, y, z] => Ok(ParamValue::Vec3([*x, *y, *z])),
                    [x, y, z, w] => Ok(ParamValue::Vec4([*x, *y, *z, *w])),
                    _ => Err(DslError::new(
                        tok.span,
                        format!(
                            "expected 2, 3, or 4 vector components, found {}",
                            comps.len()
                        ),
                    )),
                }
            }
            _ => Err(DslError::new(
                tok.span,
                format!("expected literal value, found {:?}", tok.kind),
            )),
        }
    }

    fn parse_easing(&mut self) -> Result<Easing, DslError> {
        let (name, span) = self.take_ident()?;
        Easing::parse_name(&name)
            .ok_or_else(|| DslError::new(span, format!("unknown easing `{name}`")))
    }
}

/// Parses a `.sheaf` text pipeline into a [`Graph`].
pub fn parse_str(src: &str) -> Result<Graph, DslError> {
    let tokens = Lexer::new(src).tokenize()?;
    Parser::new(tokens).parse_graph()
}

/// Formats a [`Graph`] back into canonical `.sheaf` DSL text (supporting two-way UI/code sync).
pub fn format_graph(graph: &Graph) -> String {
    let mut out = String::new();
    let _ = write!(
        out,
        "scene {}x{} @ {}fps, duration {}s",
        graph.scene.width,
        graph.scene.height,
        graph.scene.fps,
        fmt_f64(graph.scene.duration)
    );
    if graph.scene.mode != ExecutionMode::Timeline {
        let _ = write!(out, ", mode {}", graph.scene.mode);
    }
    out.push_str("\n\n");

    if !graph.tracks.is_empty() {
        for track in graph.tracks.values() {
            match &track.kind {
                TrackKind::Curve(c) => {
                    let _ = writeln!(out, "{} = {}", track.id, format_curve(c));
                }
                TrackKind::Sampled(s) => {
                    let _ = writeln!(
                        out,
                        "# sampled track `{}` ({} samples @ {}fps)",
                        track.id,
                        s.values.len(),
                        fmt_f64(s.fps)
                    );
                }
            }
        }
        out.push('\n');
    }

    if !graph.audio.is_empty() {
        for clip in &graph.audio {
            let _ = write!(out, "audio(\"{}\"", escape_str(&clip.path));
            if !clip.id.starts_with("audio_") {
                let _ = write!(out, ", id: \"{}\"", escape_str(&clip.id));
            }
            if clip.start.abs() > 1e-9 {
                let _ = write!(out, ", start: {}s", fmt_f64(clip.start));
            }
            if clip.offset.abs() > 1e-9 {
                let _ = write!(out, ", offset: {}s", fmt_f64(clip.offset));
            }
            if (clip.gain - 1.0).abs() > 1e-5 {
                let _ = write!(out, ", gain: {}", ParamValue::Float(clip.gain));
            }
            out.push_str(")\n");
        }
        out.push('\n');
    }

    for node in &graph.nodes {
        match &node.kind {
            NodeKind::Shader {
                path,
                entry,
                inputs,
                params,
            } => {
                let _ = write!(out, "{} = shader(\"{}\"", node.id, escape_str(path));
                if let Some(entry_name) = entry {
                    let _ = write!(out, ", entry: \"{}\"", escape_str(entry_name));
                }
                for (k, v) in inputs {
                    let _ = write!(out, ", {k}: {v}");
                }
                for (k, expr) in params {
                    let _ = write!(out, ", {k}: {}", format_expr(expr));
                }
                out.push_str(")\n");
            }
            NodeKind::Composite { base, layers } => {
                let _ = write!(out, "{} = composite({base}", node.id);
                for layer in layers {
                    let _ = write!(out, ", {}: {}", layer.source, layer.blend);
                    if layer.opacity != ParamExpr::Const(ParamValue::Float(1.0)) {
                        let _ = write!(out, " @ {}", format_expr(&layer.opacity));
                    }
                }
                out.push_str(")\n");
            }
            NodeKind::Text {
                content,
                size,
                pos,
                color,
                opacity,
                align,
                reveal,
                font,
            } => {
                let _ = write!(
                    out,
                    "{} = text(\"{}\", size: {}, pos: {}, color: {}, opacity: {}",
                    node.id,
                    escape_str(content),
                    format_expr(size),
                    format_expr(pos),
                    format_expr(color),
                    format_expr(opacity)
                );
                if *align != TextAlign::Left {
                    let _ = write!(out, ", align: {align}");
                }
                if *reveal != ParamExpr::Const(ParamValue::Float(1.0)) {
                    let _ = write!(out, ", reveal: {}", format_expr(reveal));
                }
                if let Some(font_path) = font {
                    let _ = write!(out, ", font: \"{}\"", escape_str(font_path));
                }
                out.push_str(")\n");
            }
            NodeKind::Typst {
                source,
                ppi,
                pos,
                scale,
                opacity,
                align,
                reveal,
            } => {
                let _ = write!(
                    out,
                    "{} = typst(\"{}\", pos: {}, scale: {}, opacity: {}",
                    node.id,
                    escape_str(source),
                    format_expr(pos),
                    format_expr(scale),
                    format_expr(opacity)
                );
                if (*ppi - 288.0).abs() > 1e-3 {
                    let _ = write!(out, ", ppi: {}", ParamValue::Float(*ppi));
                }
                if *align != TextAlign::Left {
                    let _ = write!(out, ", align: {align}");
                }
                if *reveal != ParamExpr::Const(ParamValue::Float(1.0)) {
                    let _ = write!(out, ", reveal: {}", format_expr(reveal));
                }
                out.push_str(")\n");
            }
            NodeKind::Overlay {
                path,
                pos,
                scale,
                opacity,
            } => {
                let _ = writeln!(
                    out,
                    "{} = overlay(\"{}\", pos: {}, scale: {}, opacity: {})",
                    node.id,
                    escape_str(path),
                    format_expr(pos),
                    format_expr(scale),
                    format_expr(opacity)
                );
            }
            NodeKind::Feedback { source, init } => {
                let _ = write!(out, "{} = feedback({source}", node.id);
                if let Some(init_node) = init {
                    let _ = write!(out, ", init: {init_node}");
                }
                out.push_str(")\n");
            }
            NodeKind::Switch {
                selector,
                cases,
                default,
            } => {
                let _ = write!(out, "{} = switch({}", node.id, format_expr(selector));
                for c in cases {
                    let _ = write!(out, ", {c}");
                }
                if cases.first() != Some(default) || cases.is_empty() {
                    let _ = write!(out, ", default: {default}");
                }
                out.push_str(")\n");
            }
        }
    }

    out
}

fn format_curve(curve: &FCurve) -> String {
    let parts: Vec<String> = curve
        .keys
        .iter()
        .map(|k| {
            let t = fmt_f64(k.time);
            let v = ParamValue::Float(k.value);
            match (k.interp, k.handle_mode) {
                (Interp::Hold, _) => format!("{t}s: {v} hold"),
                (Interp::Linear, _) => format!("{t}s: {v} linear"),
                (Interp::Bezier, HandleMode::Auto) => format!("{t}s: {v} auto"),
                (Interp::Bezier, HandleMode::Aligned) => format!(
                    "{t}s: {v} aligned(in: [{}, {}], out: [{}, {}])",
                    fmt_f64(f64::from(k.in_handle[0])),
                    fmt_f64(f64::from(k.in_handle[1])),
                    fmt_f64(f64::from(k.out_handle[0])),
                    fmt_f64(f64::from(k.out_handle[1])),
                ),
                (Interp::Bezier, HandleMode::Free) => format!(
                    "{t}s: {v} free(in: [{}, {}], out: [{}, {}])",
                    fmt_f64(f64::from(k.in_handle[0])),
                    fmt_f64(f64::from(k.in_handle[1])),
                    fmt_f64(f64::from(k.out_handle[0])),
                    fmt_f64(f64::from(k.out_handle[1])),
                ),
                (Interp::Bezier, mode) => format!("{t}s: {v} {mode}"),
            }
        })
        .collect();
    format!("curve({})", parts.join(", "))
}

fn format_expr(expr: &ParamExpr) -> String {
    match expr {
        ParamExpr::Const(v) => v.to_string(),
        ParamExpr::Track(id) => id.0.clone(),
        ParamExpr::Curve(c) => format_curve(c),
        ParamExpr::Anim {
            from,
            to,
            start,
            end,
            ease,
        } => {
            if *ease == Easing::Linear {
                format!(
                    "anim({from} -> {to}, {}s..{}s)",
                    fmt_f64(*start),
                    fmt_f64(*end)
                )
            } else {
                format!(
                    "anim({from} -> {to}, {}s..{}s, ease: {ease})",
                    fmt_f64(*start),
                    fmt_f64(*end)
                )
            }
        }
        ParamExpr::Keyframes(frames) => {
            let parts: Vec<_> = frames
                .iter()
                .map(|kf| {
                    if kf.ease == Easing::Linear {
                        format!("{}s: {}", fmt_f64(kf.time), kf.value)
                    } else {
                        format!("{}s: {} ease {}", fmt_f64(kf.time), kf.value, kf.ease)
                    }
                })
                .collect();
            format!("keyframes({})", parts.join(", "))
        }
    }
}

fn fmt_f64(v: f64) -> String {
    if v.fract() == 0.0 && v.abs() < 1e9 {
        format!("{v:.1}")
    } else {
        format!("{v}")
    }
}

fn escape_str(s: &str) -> String {
    s.replace('\\', "\\\\")
        .replace('"', "\\\"")
        .replace('\n', "\\n")
        .replace('\t', "\\t")
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::validate::compile;

    const SAMPLE_DSL: &str = r#"
scene 1280x720 @ 60fps, duration 6s

# Animated parameters
sep = anim(0.15 -> 0.45, 0s..6s, ease: cubic_in_out)
glow_strength = keyframes(
    0s: 0.4,
    3s: 1.3 ease smoothstep,
    6s: 0.6 ease smoothstep,
)

field = shader("shaders/interference.wgsl", freq: 20.0, separation: sep)
glow = shader("shaders/bloom.wgsl", src: field, threshold: 0.85, intensity: glow_strength)
out = composite(field, glow: add)
"#;

    #[test]
    fn parses_formats_and_roundtrips_cleanly() {
        let g1 = parse_str(SAMPLE_DSL).unwrap();
        assert_eq!(g1.scene.width, 1280);
        assert_eq!(g1.scene.height, 720);
        assert_eq!(g1.output, NodeId::from("out"));
        assert_eq!(g1.nodes.len(), 3);

        let compiled = compile(&g1, None).unwrap();
        assert_eq!(compiled.passes.len(), 3);

        let formatted = format_graph(&g1);
        let g2 = parse_str(&formatted).unwrap();
        assert_eq!(g1.scene, g2.scene);
        assert_eq!(g1.output, g2.output);
        assert_eq!(g1.nodes.len(), g2.nodes.len());
        for (a, b) in g1.nodes.iter().zip(g2.nodes.iter()) {
            assert_eq!(a.id, b.id);
            assert_eq!(a.kind, b.kind);
        }
    }

    #[test]
    fn reports_line_and_column_for_unknown_identifiers() {
        let bad = "scene 640x480 @ 60fps, duration 2s\na = shader(\"a.wgsl\", src: missing)\n";
        let err = parse_str(bad).unwrap_err();
        assert_eq!(err.span.line, 2);
        assert!(err.message.contains("missing"));
    }

    #[test]
    fn parses_and_roundtrips_text_overlay_and_feedback() {
        let dsl = r#"
scene 1280x720 @ 60fps, duration 4s

fade = anim(0.0 -> 1.0, 0s..1s, ease: smoothstep)
prev = feedback(state)
state = shader("sim.wgsl", prev: prev)
title = text("H₁(X)\nLine 2", size: 52.0, pos: [0.05, 0.06], color: [0.9, 0.95, 1.0, 1.0], opacity: fade)
plate = overlay("eq.png", pos: [0.1, 0.2], scale: 0.5, opacity: 0.9)
out = composite(state, title: over, plate: over)
"#;
        let g1 = parse_str(dsl).unwrap();
        assert!(matches!(
            &g1.nodes[2].kind,
            NodeKind::Text { content, .. } if content == "H₁(X)\nLine 2"
        ));
        let compiled = compile(&g1, None).unwrap();
        assert_eq!(compiled.passes.len(), 5);
        assert_eq!(compiled.feedback_sources, vec![(NodeId::from("prev"), 1)]);

        let formatted = format_graph(&g1);
        let g2 = parse_str(&formatted).unwrap();
        assert_eq!(g1.nodes.len(), g2.nodes.len());
        for (a, b) in g1.nodes.iter().zip(g2.nodes.iter()) {
            assert_eq!(a.id, b.id);
            assert_eq!(a.kind, b.kind);
        }
    }

    #[test]
    fn parses_and_roundtrips_curve_switch_and_stateful_mode() {
        let dsl = r#"
scene 1280x720 @ 60fps, duration 6s, mode stateful

amp = curve(0s: 0.0 auto, 3s: 1.0 aligned(in: [-0.8, 0.0], out: [0.8, 0.0]), 6s: 0.2 ease_out)
branch = curve(0s: 0.0 hold, 3s: 1.0 hold)

a = shader("a.wgsl", amp: amp)
b = shader("b.wgsl", amp: amp)
out = switch(branch, a, b, default: a)
"#;
        let g1 = parse_str(dsl).unwrap();
        assert_eq!(g1.scene.mode, ExecutionMode::Stateful);
        assert_eq!(g1.tracks.len(), 2);
        let formatted = format_graph(&g1);
        let g2 = parse_str(&formatted).unwrap();
        assert_eq!(g1.scene, g2.scene);
        assert_eq!(g1.tracks, g2.tracks);
        for (a, b) in g1.nodes.iter().zip(g2.nodes.iter()) {
            assert_eq!(a.id, b.id);
            assert_eq!(a.kind, b.kind);
        }
    }

    #[test]
    fn parses_and_roundtrips_audio_kinetic_text_and_typst() {
        let dsl = r#"
scene 1280x720 @ 60fps, duration 4s

audio("beat.wav", start: 0.5s, offset: 0.25s, gain: 0.85)
r = curve(0s: 0.0 auto, 1.5s: 1.0 auto)

bg = shader("ring.wgsl")
eq = typst("$ hat(f)(xi) = integral f(t) e^(-2 pi i xi t) dif t $", ppi: 300.0, pos: [0.5, 0.2], scale: 0.7, opacity: 1.0, align: center, reveal: r)
hud = text("t = {time:.2f}", size: 28.0, pos: [0.5, 0.88], color: [1.0, 1.0, 1.0, 1.0], opacity: 0.9, align: center, reveal: r)
out = composite(bg, eq: over, hud: over)
"#;
        let g1 = parse_str(dsl).unwrap();
        assert_eq!(g1.audio.len(), 1);
        assert_eq!(g1.audio[0].path, "beat.wav");
        assert!((g1.audio[0].gain - 0.85).abs() < 1e-5);
        assert!(matches!(
            &g1.nodes[1].kind,
            NodeKind::Typst {
                align: TextAlign::Center,
                ..
            }
        ));
        assert!(matches!(
            &g1.nodes[2].kind,
            NodeKind::Text {
                align: TextAlign::Center,
                ..
            }
        ));

        let compiled = compile(&g1, None).unwrap();
        assert_eq!(compiled.passes.len(), 4);

        let formatted = format_graph(&g1);
        let g2 = parse_str(&formatted).unwrap();
        assert_eq!(g1.audio, g2.audio);
        assert_eq!(g1.tracks, g2.tracks);
        for (a, b) in g1.nodes.iter().zip(g2.nodes.iter()) {
            assert_eq!(a.id, b.id);
            assert_eq!(a.kind, b.kind);
        }
    }
}
