//! Conversion between the two decision wire formats `/v1/systemone` and
//! `/v1/decisions` speak, for a request whose upstream speaks the other one.
//!
//! - **System One** (TypeSafe's format, also served by Microsoft Foundry and
//!   OpenRouter): `{model, state, questions: {<name>: noul | choice | score}}`
//!   answered by `{model, answers: {<name>: …}, usage}`.
//! - **Decisions** (OpenAI's format): `{model, input, questions: [predicate |
//!   choice | score | box]}` answered by `{model, answers: [...in question order],
//!   usage}`.
//!
//! Both directions go through one intermediate shape ([`Request`] and
//! [`Answer`]), so each format has exactly one reader and one writer. The
//! mapping follows the mainstream gateway convention for these two formats:
//!
//! - message input becomes a `state` string joined with blank lines; each
//!   `input_image` becomes a System One asset whose name stands in the
//!   state where the image stood, and only when the outbound request carries
//!   `TypeSafe-Danger-Zone-Images: true` (the opt-in TypeSafe requires for
//!   image input), as box questions do;
//! - System One `assets` go the other way as `input_image` parts of one user
//!   message, each where the state names it;
//! - System One keys are the question names when every question has a
//!   distinct one, else `"0".."n-1"` for all of them, mapped back by position;
//! - a noul question's `true` / `false` criteria fold into the predicate's
//!   instructions, and a predicate becomes a noul with instructions only;
//! - boolean choice values travel as the keys `"true"` / `"false"` and are
//!   restored on the way back;
//! - score levels travel as `"label: description"` criteria, and answers come
//!   back labelled from the request, with a level the upstream gave no
//!   probability reported as 0;
//! - an answer that is missing, or whose `type` is not its question's, is a
//!   refusal on the Decisions side and an absent key on the System One side;
//!   a response without its `answers` collection, or with an answer that
//!   lacks a field its own type requires, fails as a whole instead, since the
//!   upstream did not answer in its format;
//! - anything one format has no place for is dropped.
//!
//! Object member order is load-bearing here (question order IS answer order on
//! the Decisions side, and choice order is the option order a model is shown),
//! and `serde_json::Map` sorts its keys, so the request side reads into
//! [`Json`], which keeps document order.

use std::collections::{HashMap, HashSet};

use base64::Engine as _;

use serde::de::{Deserialize, Deserializer, MapAccess, SeqAccess, Visitor};
use serde::ser::{Serialize, SerializeMap, SerializeSeq, Serializer};
use serde_json::Value;

use crate::error::ProxyError;

/// A JSON value whose objects keep their members in document order.
#[derive(Debug, Clone, PartialEq)]
pub(crate) enum Json {
    Null,
    Bool(bool),
    Number(serde_json::Number),
    String(String),
    Array(Vec<Json>),
    Object(Vec<(String, Json)>),
}

impl Json {
    fn get(&self, key: &str) -> Option<&Json> {
        match self {
            // The last occurrence wins, as it does for `serde_json::Value`.
            Json::Object(members) => members.iter().rev().find(|(k, _)| k == key).map(|(_, v)| v),
            _ => None,
        }
    }

    /// A member that is present and not `null`.
    fn field(&self, key: &str) -> Option<&Json> {
        self.get(key).filter(|v| !matches!(v, Json::Null))
    }

    /// The top-level `model` string of a request.
    pub(crate) fn model(&self) -> Option<&str> {
        self.get("model").and_then(Json::as_str)
    }

    /// This document with its top-level `model` replaced.
    pub(crate) fn with_model(&self, model: &str) -> Json {
        match self {
            Json::Object(members) => Json::Object(
                members
                    .iter()
                    .filter(|(k, _)| k != "model")
                    .cloned()
                    .chain([("model".to_owned(), Json::str(model))])
                    .collect(),
            ),
            other => other.clone(),
        }
    }

    fn as_str(&self) -> Option<&str> {
        match self {
            Json::String(s) => Some(s),
            _ => None,
        }
    }

    /// The value as model-facing text: a string as-is, anything else as
    /// compact JSON.
    fn text(&self) -> String {
        match self {
            Json::String(s) => s.clone(),
            other => serde_json::to_string(other).unwrap_or_default(),
        }
    }

    fn number(n: f64) -> Json {
        serde_json::Number::from_f64(n).map_or(Json::Null, Json::Number)
    }

    fn str(s: impl Into<String>) -> Json {
        Json::String(s.into())
    }
}

impl From<&Value> for Json {
    fn from(v: &Value) -> Self {
        match v {
            Value::Null => Json::Null,
            Value::Bool(b) => Json::Bool(*b),
            Value::Number(n) => Json::Number(n.clone()),
            Value::String(s) => Json::String(s.clone()),
            Value::Array(a) => Json::Array(a.iter().map(Json::from).collect()),
            Value::Object(o) => {
                Json::Object(o.iter().map(|(k, v)| (k.clone(), v.into())).collect())
            }
        }
    }
}

impl Serialize for Json {
    fn serialize<S: Serializer>(&self, s: S) -> Result<S::Ok, S::Error> {
        match self {
            Json::Null => s.serialize_unit(),
            Json::Bool(b) => s.serialize_bool(*b),
            Json::Number(n) => n.serialize(s),
            Json::String(v) => s.serialize_str(v),
            Json::Array(items) => {
                let mut seq = s.serialize_seq(Some(items.len()))?;
                for item in items {
                    seq.serialize_element(item)?;
                }
                seq.end()
            }
            Json::Object(members) => {
                let mut map = s.serialize_map(Some(members.len()))?;
                for (k, v) in members {
                    map.serialize_entry(k, v)?;
                }
                map.end()
            }
        }
    }
}

impl<'de> Deserialize<'de> for Json {
    fn deserialize<D: Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        struct JsonVisitor;
        impl<'de> Visitor<'de> for JsonVisitor {
            type Value = Json;
            fn expecting(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                f.write_str("any JSON value")
            }
            fn visit_unit<E>(self) -> Result<Json, E> {
                Ok(Json::Null)
            }
            fn visit_none<E>(self) -> Result<Json, E> {
                Ok(Json::Null)
            }
            fn visit_bool<E>(self, v: bool) -> Result<Json, E> {
                Ok(Json::Bool(v))
            }
            fn visit_i64<E>(self, v: i64) -> Result<Json, E> {
                Ok(Json::Number(v.into()))
            }
            fn visit_u64<E>(self, v: u64) -> Result<Json, E> {
                Ok(Json::Number(v.into()))
            }
            fn visit_f64<E>(self, v: f64) -> Result<Json, E> {
                Ok(Json::number(v))
            }
            fn visit_str<E>(self, v: &str) -> Result<Json, E> {
                Ok(Json::String(v.to_owned()))
            }
            fn visit_string<E>(self, v: String) -> Result<Json, E> {
                Ok(Json::String(v))
            }
            fn visit_seq<A: SeqAccess<'de>>(self, mut seq: A) -> Result<Json, A::Error> {
                let mut items = Vec::new();
                while let Some(item) = seq.next_element()? {
                    items.push(item);
                }
                Ok(Json::Array(items))
            }
            fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<Json, A::Error> {
                let mut members = Vec::new();
                while let Some((k, v)) = map.next_entry::<String, Json>()? {
                    members.push((k, v));
                }
                Ok(Json::Object(members))
            }
        }
        d.deserialize_any(JsonVisitor)
    }
}

// ---------------------------------------------------------------------------
// The intermediate request
// ---------------------------------------------------------------------------

pub(crate) struct Request {
    input: Input,
    /// System One's named images, which the state references by name.
    assets: Vec<(String, Asset)>,
    questions: Vec<Question>,
    safety_identifier: Option<String>,
    /// System One's embedded media clips; there is no Decisions equivalent.
    audio: Option<Json>,
    videos: Option<Json>,
}

impl Request {
    /// The request without its input and media: what reading and writing the
    /// answers needs.
    pub(crate) fn questions_only(self) -> Self {
        Self {
            input: Input::State(Json::Null),
            assets: Vec::new(),
            audio: None,
            videos: None,
            ..self
        }
    }
}

enum Input {
    State(Json),
    Messages(Vec<Vec<Part>>),
}

enum Part {
    Text(String),
    /// An `input_image`, or why it cannot become an asset; the reason is
    /// only reported once the opt-in header is known to be there.
    Image(Result<Image, String>),
}

enum Image {
    Inline(Asset),
    /// An `http(s)` URL the gateway downloads, with where the request
    /// names it.
    Remote {
        url: String,
        location: String,
    },
}

/// A System One image asset.
#[derive(Clone, PartialEq, Eq, Hash)]
struct Asset {
    format: String,
    data_base64: String,
}

/// The header a System One upstream requires before it accepts images or
/// box questions.
pub(crate) const DANGER_ZONE_IMAGES: &str = "typesafe-danger-zone-images";

/// What the image input of one System One upstream call has to work with.
#[derive(Default)]
pub(crate) struct Images<'a> {
    /// The outbound request carries `TypeSafe-Danger-Zone-Images: true`.
    pub opted_in: bool,
    /// The downloads of the request's `http(s)` image URLs.
    pub fetched: Option<&'a aisix_gateway::media_fetch::FetchedMedia>,
}

impl Images<'_> {
    /// Whether `headers` opt in to image input.
    pub(crate) fn opted_in(headers: &axum::http::HeaderMap) -> bool {
        headers.get_all(DANGER_ZONE_IMAGES).iter().any(|v| {
            v.to_str()
                .is_ok_and(|v| v.trim().eq_ignore_ascii_case("true"))
        })
    }
}

struct Question {
    name: Option<String>,
    instructions: Option<Json>,
    kind: Kind,
}

enum Kind {
    /// A noul (System One) / predicate (Decisions) question.
    Predicate {
        criteria: Option<Vec<(String, Json)>>,
    },
    Choice(Vec<ChoiceOption>),
    Score(Vec<Level>),
    /// A bounding-box question about an image.
    Box,
}

struct ChoiceOption {
    value: ChoiceValue,
    description: Option<Json>,
}

#[derive(Debug, Clone, PartialEq)]
pub(crate) enum ChoiceValue {
    Text(String),
    Bool(bool),
}

impl ChoiceValue {
    /// The System One key a value travels as.
    fn key(&self) -> String {
        match self {
            ChoiceValue::Text(s) => s.clone(),
            ChoiceValue::Bool(b) => b.to_string(),
        }
    }

    fn to_json(&self) -> Json {
        match self {
            ChoiceValue::Text(s) => Json::str(s.clone()),
            ChoiceValue::Bool(b) => Json::Bool(*b),
        }
    }

    fn from_value(v: &Value) -> Option<Self> {
        match v {
            Value::String(s) => Some(ChoiceValue::Text(s.clone())),
            Value::Bool(b) => Some(ChoiceValue::Bool(*b)),
            _ => None,
        }
    }
}

struct Level {
    label: Json,
    description: Option<String>,
}

const NOT_AN_OBJECT: &str = "request body must be a JSON object";

/// Read a `/v1/systemone` request body.
pub(crate) fn parse_systemone_request(doc: &Json) -> Result<Request, String> {
    let Json::Object(_) = doc else {
        return Err(NOT_AN_OBJECT.into());
    };
    let state = doc.field("state").ok_or("`state` is required")?.clone();
    let Some(Json::Object(entries)) = doc.get("questions") else {
        return Err("`questions` must be an object of named questions".into());
    };
    if entries.is_empty() {
        return Err("`questions` must not be empty".into());
    }
    // A repeated name is one question, the last spelling winning, as it is
    // for every other JSON reader of the same body.
    let mut names = HashSet::with_capacity(entries.len());
    let mut last: Vec<&(String, Json)> = entries
        .iter()
        .rev()
        .filter(|(name, _)| names.insert(name.as_str()))
        .collect();
    last.reverse();
    let questions = last
        .into_iter()
        .map(|(name, q)| systemone_question(name, q))
        .collect::<Result<_, _>>()?;
    Ok(Request {
        input: Input::State(state),
        assets: systemone_assets(doc)?,
        questions,
        safety_identifier: None,
        audio: doc.field("audio").cloned(),
        videos: doc.field("videos").cloned(),
    })
}

fn systemone_assets(doc: &Json) -> Result<Vec<(String, Asset)>, String> {
    let entries = match doc.field("assets") {
        None => return Ok(Vec::new()),
        Some(Json::Object(entries)) => entries,
        Some(_) => return Err("`assets` must be an object of named images".into()),
    };
    let mut assets: Vec<(String, Asset)> = Vec::new();
    let mut index: HashMap<String, usize> = HashMap::new();
    for (name, asset) in entries {
        if name.trim().is_empty() {
            return Err("an asset name must not be blank".into());
        }
        let field = |key: &str| match asset.get(key) {
            Some(Json::String(s)) if !s.is_empty() => Ok(s.clone()),
            _ => Err(format!(
                "asset `{name}`: `{key}` must be a non-empty string"
            )),
        };
        let asset = Asset {
            format: field("format")?,
            data_base64: field("data_base64")?,
        };
        // A repeated name is one asset, the last spelling winning.
        match index.get(name) {
            Some(&i) => assets[i] = (name.clone(), asset),
            None => {
                index.insert(name.clone(), assets.len());
                assets.push((name.clone(), asset));
            }
        }
    }
    Ok(assets)
}

fn systemone_question(name: &str, q: &Json) -> Result<Question, String> {
    let Json::Object(_) = q else {
        return Err(format!("question `{name}` must be an object"));
    };
    let instructions = q.field("instructions").cloned();
    let kind = match q.get("type").and_then(Json::as_str) {
        Some("noul") => {
            let criteria = match q.field("criteria") {
                None => None,
                Some(Json::Object(rules)) => {
                    if rules.iter().any(|(k, _)| k != "true" && k != "false") {
                        return Err(format!(
                            "question `{name}`: noul criteria keys must be `true` or `false`"
                        ));
                    }
                    Some(rules.clone())
                }
                Some(_) => {
                    return Err(format!(
                        "question `{name}`: noul criteria must be an object"
                    ))
                }
            };
            if instructions.is_none() && criteria.is_none() {
                return Err(format!(
                    "question `{name}`: a noul question needs instructions or criteria"
                ));
            }
            Kind::Predicate { criteria }
        }
        Some("choice") => match q.get("criteria") {
            Some(Json::Object(options)) if !options.is_empty() => Kind::Choice(
                options
                    .iter()
                    .map(|(value, description)| ChoiceOption {
                        value: ChoiceValue::Text(value.clone()),
                        description: (!matches!(description, Json::Null))
                            .then(|| description.clone()),
                    })
                    .collect(),
            ),
            _ => {
                return Err(format!(
                    "question `{name}`: choice criteria must be a non-empty object of options"
                ))
            }
        },
        Some("score") => match q.get("criteria") {
            Some(Json::Array(levels)) if !levels.is_empty() => Kind::Score(
                levels
                    .iter()
                    .map(|label| Level {
                        label: label.clone(),
                        description: None,
                    })
                    .collect(),
            ),
            _ => {
                return Err(format!(
                    "question `{name}`: score criteria must be a non-empty array of levels"
                ))
            }
        },
        Some("box") => {
            if instructions.is_none() {
                return Err(format!(
                    "question `{name}`: a box question needs instructions"
                ));
            }
            Kind::Box
        }
        _ => {
            return Err(format!(
                "question `{name}` has an unsupported type; expected noul, choice, score or box"
            ))
        }
    };
    Ok(Question {
        name: Some(name.to_owned()),
        instructions,
        kind,
    })
}

/// A multipart `/v1/systemone` request with every file part inlined into
/// the asset whose `part` names it: `data_base64` from the bytes, `format`
/// from the bytes' signature or else the asset's own, and `part` dropped.
/// Every file part must be named by exactly one asset, and every asset's
/// `part` must name a file part.
pub(crate) fn inline_form_assets(
    doc: Json,
    files: Vec<(String, bytes::Bytes)>,
) -> Result<Json, String> {
    let Json::Object(mut members) = doc else {
        return Err(NOT_AN_OBJECT.into());
    };
    let mut files: HashMap<String, bytes::Bytes> = {
        let mut map = HashMap::new();
        for (name, data) in files {
            if map.insert(name.clone(), data).is_some() {
                return Err(format!("multipart part `{name}` is repeated"));
            }
        }
        map
    };
    let unclaimed = |files: &HashMap<String, bytes::Bytes>| {
        let mut names: Vec<&String> = files.keys().collect();
        names.sort();
        format!(
            "multipart parts {names:?} are not named by any asset's `part`; every part besides \
             `request` must be named by exactly one asset"
        )
    };
    let Some((_, Json::Object(assets))) = members.iter_mut().rev().find(|(k, _)| k == "assets")
    else {
        return if files.is_empty() {
            Ok(Json::Object(members))
        } else {
            Err(unclaimed(&files))
        };
    };
    for (name, asset) in assets.iter_mut() {
        let Json::Object(fields) = asset else {
            continue;
        };
        let part = match fields.iter().rev().find(|(k, _)| k == "part") {
            None => continue,
            Some((_, Json::String(part))) => part.clone(),
            Some(_) => return Err(format!("asset `{name}`: `part` must be a string")),
        };
        let data = files.remove(&part).ok_or_else(|| {
            format!("asset `{name}` names multipart part `{part}`, which the body does not have or another asset already names")
        })?;
        let own_format = fields
            .iter()
            .rev()
            .find(|(k, _)| k == "format")
            .and_then(|(_, v)| v.as_str())
            .map(str::to_owned);
        let format = sniff_image_format(&data)
            .map(str::to_owned)
            .or(own_format)
            .ok_or_else(|| {
                format!(
                    "asset `{name}`: the format of part `{part}` cannot be told from its bytes; \
                     set the asset's `format`"
                )
            })?;
        fields.retain(|(k, _)| !matches!(k.as_str(), "part" | "format" | "data_base64"));
        fields.push(("format".to_owned(), Json::str(format)));
        fields.push((
            "data_base64".to_owned(),
            Json::str(base64::engine::general_purpose::STANDARD.encode(&data)),
        ));
    }
    if !files.is_empty() {
        return Err(unclaimed(&files));
    }
    Ok(Json::Object(members))
}

/// The image format a file's signature shows.
fn sniff_image_format(data: &[u8]) -> Option<&'static str> {
    if data.starts_with(b"\x89PNG\r\n\x1a\n") {
        Some("png")
    } else if data.starts_with(b"GIF8") && data.get(5) == Some(&b'a') {
        Some("gif")
    } else if data.starts_with(&[0xff, 0xd8, 0xff]) {
        Some("jpeg")
    } else if data.starts_with(b"RIFF") && data.get(8..12) == Some(b"WEBP") {
        Some("webp")
    } else {
        None
    }
}

/// Read a `/v1/decisions` request body.
pub(crate) fn parse_decisions_request(doc: &Json) -> Result<Request, String> {
    let Json::Object(_) = doc else {
        return Err(NOT_AN_OBJECT.into());
    };
    let input = match doc.get("input") {
        Some(Json::String(s)) => Input::State(Json::str(s.clone())),
        Some(Json::Array(messages)) => Input::Messages(
            messages
                .iter()
                .enumerate()
                .map(|(i, m)| input_message(i, m))
                .collect::<Result<_, _>>()?,
        ),
        _ => return Err("`input` must be a string or an array of input messages".into()),
    };
    let Some(Json::Array(items)) = doc.get("questions") else {
        return Err("`questions` must be an array".into());
    };
    if items.is_empty() {
        return Err("`questions` must not be empty".into());
    }
    let questions = items
        .iter()
        .enumerate()
        .map(|(i, q)| decisions_question(i, q))
        .collect::<Result<_, _>>()?;
    let safety_identifier = match doc.field("safety_identifier") {
        None => None,
        Some(Json::String(s)) => Some(s.clone()),
        Some(_) => return Err("`safety_identifier` must be a string".into()),
    };
    Ok(Request {
        input,
        assets: Vec::new(),
        questions,
        safety_identifier,
        audio: doc.field("audio").cloned(),
        videos: doc.field("videos").cloned(),
    })
}

fn input_message(i: usize, m: &Json) -> Result<Vec<Part>, String> {
    match m.field("content") {
        Some(Json::String(s)) => Ok(vec![Part::Text(s.clone())]),
        Some(Json::Array(parts)) => parts
            .iter()
            .enumerate()
            .map(|(j, p)| match p.get("type").and_then(Json::as_str) {
                Some("input_text") => p
                    .get("text")
                    .and_then(Json::as_str)
                    .map(|t| Part::Text(t.to_owned()))
                    .ok_or_else(|| format!("`input[{i}]`: an input_text part needs `text`")),
                Some("input_image") => Ok(Part::Image(input_image(
                    p,
                    &format!("input[{i}].content[{j}]"),
                ))),
                _ => Err(format!(
                    "`input[{i}]`: content parts must be input_text or input_image"
                )),
            })
            .collect(),
        _ => Err(format!(
            "`input[{i}].content` must be a string or an array of content parts"
        )),
    }
}

fn input_image(p: &Json, location: &str) -> Result<Image, String> {
    let Some(Json::String(url)) = p.field("image_url") else {
        return Err(format!(
            "`{location}`: an input_image part needs an `image_url` string to reach this \
             model's upstream; a `file_id` cannot be sent to it"
        ));
    };
    let lower = url.get(..8).unwrap_or(url).to_ascii_lowercase();
    if lower.starts_with("data:") {
        return data_url_asset(url).map(Image::Inline).ok_or_else(|| {
            format!("`{location}`: a data URL image_url must be `data:<media type>;base64,<data>`")
        });
    }
    if lower.starts_with("http://") || lower.starts_with("https://") {
        return Ok(Image::Remote {
            url: url.clone(),
            location: location.to_owned(),
        });
    }
    Err(format!(
        "`{location}`: image_url must be a base64 data URL or an http(s) URL"
    ))
}

/// The asset a `data:<mime>;base64,<data>` URL holds, its data in the
/// standard, padded base64 alphabet.
fn data_url_asset(url: &str) -> Option<Asset> {
    let (meta, data) = url.get(5..)?.split_once(',')?;
    let mut params = meta.split(';');
    let mime = params.next()?.trim();
    if !params
        .next_back()
        .is_some_and(|p| p.trim().eq_ignore_ascii_case("base64"))
    {
        return None;
    }
    let data = data.trim_end_matches('=');
    if mime.is_empty()
        || data.is_empty()
        // No base64 text has one character past a multiple of four.
        || data.len() % 4 == 1
        || !data
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'+' | b'/' | b'-' | b'_'))
    {
        return None;
    }
    let mut data: String = data
        .chars()
        .map(|c| match c {
            '-' => '+',
            '_' => '/',
            c => c,
        })
        .collect();
    while !data.len().is_multiple_of(4) {
        data.push('=');
    }
    Some(Asset {
        format: image_format(mime),
        data_base64: data,
    })
}

/// The System One `format` of an image media type.
fn image_format(mime: &str) -> String {
    let mime = mime.trim().to_ascii_lowercase();
    match mime.as_str() {
        "image/png" => "png".into(),
        "image/jpeg" | "image/jpg" => "jpg".into(),
        _ => mime
            .split_once('/')
            .map_or(mime.as_str(), |(_, subtype)| subtype)
            .to_owned(),
    }
}

/// The media type a System One image `format` names.
fn format_mime(format: &str) -> String {
    match format.to_ascii_lowercase().as_str() {
        "jpg" | "jpeg" => "image/jpeg".into(),
        other => format!("image/{other}"),
    }
}

fn decisions_question(i: usize, q: &Json) -> Result<Question, String> {
    let Json::Object(_) = q else {
        return Err(format!("`questions[{i}]` must be an object"));
    };
    let name = match q.field("name") {
        None => None,
        Some(Json::String(s)) => Some(s.clone()),
        Some(_) => return Err(format!("`questions[{i}].name` must be a string")),
    };
    let instructions = match q.get("instructions") {
        Some(Json::String(s)) => Json::str(s.clone()),
        _ => return Err(format!("`questions[{i}].instructions` must be a string")),
    };
    let kind = match q.get("type").and_then(Json::as_str) {
        Some("predicate") => Kind::Predicate { criteria: None },
        Some("choice") => {
            let Some(Json::Array(choices)) = q.get("choices") else {
                return Err(format!("`questions[{i}].choices` must be an array"));
            };
            let options = choices
                .iter()
                .map(|c| {
                    let value = match c.get("value") {
                        Some(Json::String(s)) => ChoiceValue::Text(s.clone()),
                        Some(Json::Bool(b)) => ChoiceValue::Bool(*b),
                        _ => {
                            return Err(format!(
                                "`questions[{i}].choices[].value` must be a string or a boolean"
                            ))
                        }
                    };
                    Ok(ChoiceOption {
                        value,
                        description: optional_string(c, "description", i)?.map(Json::String),
                    })
                })
                .collect::<Result<Vec<_>, String>>()?;
            let mut keys = HashSet::new();
            if !options.iter().all(|o| keys.insert(o.value.key())) {
                return Err(format!(
                    "`questions[{i}]`: choice values must be unique, and a boolean cannot share \
                     its text with a string choice"
                ));
            }
            Kind::Choice(options)
        }
        Some("score") => {
            let Some(Json::Array(levels)) = q.get("levels") else {
                return Err(format!("`questions[{i}].levels` must be an array"));
            };
            Kind::Score(
                levels
                    .iter()
                    .map(|l| {
                        let label = l.get("label").and_then(Json::as_str).ok_or_else(|| {
                            format!("`questions[{i}].levels[].label` must be a string")
                        })?;
                        Ok(Level {
                            label: Json::str(label),
                            description: optional_string(l, "description", i)?,
                        })
                    })
                    .collect::<Result<_, String>>()?,
            )
        }
        Some("box") => Kind::Box,
        _ => {
            return Err(format!(
                "`questions[{i}].type` must be predicate, choice, score or box"
            ))
        }
    };
    Ok(Question {
        name,
        instructions: Some(instructions),
        kind,
    })
}

fn optional_string(obj: &Json, key: &str, i: usize) -> Result<Option<String>, String> {
    match obj.field(key) {
        None => Ok(None),
        Some(Json::String(s)) => Ok(Some(s.clone())),
        Some(_) => Err(format!("`questions[{i}]`: `{key}` must be a string")),
    }
}

/// The System One keys of `questions`: their names when every question has
/// a distinct one, else positions for all of them.
fn systemone_keys(questions: &[Question]) -> Vec<String> {
    let names: Vec<&str> = questions.iter().filter_map(|q| q.name.as_deref()).collect();
    let distinct: HashSet<&str> = names.iter().copied().collect();
    if names.len() == questions.len() && distinct.len() == names.len() {
        names.into_iter().map(str::to_owned).collect()
    } else {
        (0..questions.len()).map(|i| i.to_string()).collect()
    }
}

/// The `http(s)` image URLs a Decisions request names, once per part, for
/// the gateway to download before [`to_systemone_request`].
pub(crate) fn remote_images(req: &Request) -> Vec<aisix_gateway::media_fetch::MediaUrl> {
    let Input::Messages(messages) = &req.input else {
        return Vec::new();
    };
    messages
        .iter()
        .flatten()
        .filter_map(|p| match p {
            Part::Image(Ok(Image::Remote { url, location })) => {
                Some(aisix_gateway::media_fetch::MediaUrl {
                    uri: url.clone(),
                    mime_type: None,
                    location: location.clone(),
                })
            }
            _ => None,
        })
        .collect()
}

/// Whether the request holds anything a System One upstream takes only
/// under the `TypeSafe-Danger-Zone-Images` opt-in.
pub(crate) fn needs_image_opt_in(req: &Request) -> bool {
    let images = match &req.input {
        Input::Messages(messages) => messages
            .iter()
            .flatten()
            .any(|p| matches!(p, Part::Image(_))),
        Input::State(_) => false,
    };
    images || req.questions.iter().any(|q| matches!(q.kind, Kind::Box))
}

/// Write the request a System One upstream receives.
pub(crate) fn to_systemone_request(
    model: &str,
    req: &Request,
    images: &Images<'_>,
) -> Result<Json, String> {
    if req.safety_identifier.is_some() {
        return Err(
            "`safety_identifier` is supported only when the model is served by OpenAI".into(),
        );
    }
    if needs_image_opt_in(req) && !images.opted_in {
        return Err(
            "input_image parts and box questions reach this model's upstream only when the \
             request opts in to image input: send the header `TypeSafe-Danger-Zone-Images: true`"
                .into(),
        );
    }
    let mut assets: HashMap<Asset, String> = HashMap::new();
    let state = match &req.input {
        Input::State(state) => state.clone(),
        Input::Messages(messages) => {
            let parts: Vec<&Part> = messages.iter().flatten().collect();
            let count = parts.iter().filter(|p| matches!(p, Part::Image(_))).count();
            let width = count.to_string().len();
            let mut position = 0;
            let mut texts = Vec::with_capacity(parts.len());
            for part in parts {
                match part {
                    Part::Text(t) => texts.push(t.clone()),
                    Part::Image(image) => {
                        position += 1;
                        let asset = image_asset(image.as_ref().map_err(Clone::clone)?, images)?;
                        // An image the request repeats is one asset, under
                        // the name of its first position.
                        let name = assets
                            .entry(asset)
                            .or_insert_with(|| format!("aisix_image_{position:0width$}"));
                        texts.push(name.clone());
                    }
                }
            }
            Json::str(texts.join("\n\n"))
        }
    };
    let mut out = vec![
        ("model".to_owned(), Json::str(model)),
        ("state".to_owned(), state),
    ];
    if !assets.is_empty() {
        let mut assets: Vec<(Asset, String)> = assets.into_iter().collect();
        // Names are numbered to one width, so this is the request's order.
        assets.sort_unstable_by(|(_, a), (_, b)| a.cmp(b));
        out.push((
            "assets".to_owned(),
            Json::Object(
                assets
                    .into_iter()
                    .map(|(a, name)| {
                        (
                            name,
                            Json::Object(vec![
                                ("type".to_owned(), Json::str("image")),
                                ("format".to_owned(), Json::str(a.format)),
                                ("data_base64".to_owned(), Json::str(a.data_base64)),
                            ]),
                        )
                    })
                    .collect(),
            ),
        ));
    }
    for (key, media) in [("audio", &req.audio), ("videos", &req.videos)] {
        if let Some(media) = media {
            out.push((key.to_owned(), media.clone()));
        }
    }
    let questions = systemone_keys(&req.questions)
        .into_iter()
        .zip(&req.questions)
        .map(|(key, q)| (key, systemone_question_json(q)))
        .collect();
    out.push(("questions".to_owned(), Json::Object(questions)));
    Ok(Json::Object(out))
}

fn image_asset(image: &Image, images: &Images<'_>) -> Result<Asset, String> {
    match image {
        Image::Inline(asset) => Ok(asset.clone()),
        Image::Remote { url, location } => {
            let fetched = images.fetched.and_then(|f| f.take(url)).ok_or_else(|| {
                format!(
                    "`{location}`: the gateway did not download {} \
                         (upstream.media_fetch is off); send the image as a base64 data URL",
                    aisix_gateway::content_part::display_uri(url)
                )
            })?;
            Ok(Asset {
                format: image_format(&fetched.mime_type),
                data_base64: fetched.data.into_base64(),
            })
        }
    }
}

fn systemone_question_json(q: &Question) -> Json {
    let mut out = Vec::new();
    let kind = match &q.kind {
        Kind::Predicate { .. } => "noul",
        Kind::Choice(_) => "choice",
        Kind::Score(_) => "score",
        Kind::Box => "box",
    };
    out.push(("type".to_owned(), Json::str(kind)));
    if let Some(instructions) = &q.instructions {
        out.push(("instructions".to_owned(), instructions.clone()));
    }
    match &q.kind {
        Kind::Predicate { criteria } => {
            if let Some(criteria) = criteria {
                out.push(("criteria".to_owned(), Json::Object(criteria.clone())));
            }
        }
        Kind::Choice(options) => out.push((
            "criteria".to_owned(),
            Json::Object(
                options
                    .iter()
                    .map(|o| (o.value.key(), o.description.clone().unwrap_or(Json::Null)))
                    .collect(),
            ),
        )),
        Kind::Score(levels) => out.push((
            "criteria".to_owned(),
            Json::Array(
                levels
                    .iter()
                    .map(|l| match &l.description {
                        None => l.label.clone(),
                        Some(d) => Json::str(format!("{}: {d}", l.label.text())),
                    })
                    .collect(),
            ),
        )),
        Kind::Box => {}
    }
    Json::Object(out)
}

/// Write the request an OpenAI Decisions upstream receives.
///
/// `body_limit` is `proxy.request_body_limit_bytes` (`0` is no limit): the
/// inbound body of `inbound_len` bytes and the image data written for every
/// asset reference share it, so repeating one asset cannot expand a small
/// request without bound.
pub(crate) fn to_decisions_request(
    model: &str,
    req: &Request,
    body_limit: usize,
    inbound_len: usize,
) -> Result<Json, ProxyError> {
    let invalid = |msg: &str| Err(ProxyError::InvalidRequest(msg.to_owned()));
    if req.audio.is_some() || req.videos.is_some() {
        return invalid(
            "audio and video input are not supported when the model is served by OpenAI",
        );
    }
    if req.questions.iter().any(|q| match &q.kind {
        Kind::Choice(options) => options.len() < 2,
        Kind::Score(levels) => levels.len() < 2,
        Kind::Predicate { .. } | Kind::Box => false,
    }) {
        return invalid(
            "OpenAI needs at least 2 choices or levels on every choice or score question",
        );
    }
    let input = match &req.input {
        Input::State(state) if req.assets.is_empty() => Json::str(state.text()),
        Input::State(state) => assets_input(state, req, body_limit, inbound_len)?,
        // A Decisions request never reaches here: it is forwarded verbatim
        // to a Decisions upstream.
        Input::Messages(_) => {
            return invalid("message input cannot be converted for this model's upstream")
        }
    };
    let questions = req.questions.iter().map(decisions_question_json).collect();
    let mut out = vec![
        ("model".to_owned(), Json::str(model)),
        ("input".to_owned(), input),
        ("questions".to_owned(), Json::Array(questions)),
    ];
    if let Some(id) = &req.safety_identifier {
        out.push(("safety_identifier".to_owned(), Json::str(id.clone())));
    }
    Ok(Json::Object(out))
}

/// The Decisions `input` of a System One state that names assets: one user
/// message carrying the state as text, with every asset name found in a
/// string of the state replaced by its image. An object state is rendered as
/// compact JSON; only its string values are searched, never its keys, and a
/// value that is exactly an asset name is replaced whole.
fn assets_input(
    state: &Json,
    req: &Request,
    body_limit: usize,
    inbound_len: usize,
) -> Result<Json, ProxyError> {
    // Leftmost match first, and the longer of two names that start there.
    let names = aho_corasick::AhoCorasick::builder()
        .match_kind(aho_corasick::MatchKind::LeftmostLongest)
        .build(req.assets.iter().map(|(name, _)| name))
        .map_err(|e| {
            ProxyError::InvalidRequest(format!("the asset names cannot be matched: {e}"))
        })?;
    for q in &req.questions {
        if let Some(hit) = question_texts(q).into_iter().find_map(|t| names.find(t)) {
            return Err(ProxyError::InvalidRequest(format!(
                "asset `{}` is referenced by a question, which cannot carry an image when \
                 the model is served by OpenAI; reference assets from `state` only",
                req.assets[hit.pattern().as_usize()].0
            )));
        }
    }
    let mut parts = AssetParts {
        names: &names,
        req,
        parts: Vec::new(),
        text: String::new(),
        used: vec![false; req.assets.len()],
        body_limit,
        size: inbound_len,
    };
    match state {
        Json::String(s) => parts.split(s, |t| t.to_owned()),
        other => parts.render(other),
    }
    if !parts.text.is_empty() {
        let text = std::mem::take(&mut parts.text);
        parts.parts.push(input_text(&text));
    }
    if body_limit > 0 && parts.size > body_limit {
        return Err(ProxyError::RequestTooLarge {
            limit_bytes: body_limit,
        });
    }
    if let Some(i) = parts.used.iter().position(|u| !u) {
        return Err(ProxyError::InvalidRequest(format!(
            "asset `{}` is not referenced by `state`; every asset must be named where its \
             image belongs",
            req.assets[i].0
        )));
    }
    Ok(Json::Array(vec![Json::Object(vec![
        ("role".to_owned(), Json::str("user")),
        ("content".to_owned(), Json::Array(parts.parts)),
    ])]))
}

/// The content parts of [`assets_input`], built in rendering order.
struct AssetParts<'a> {
    names: &'a aho_corasick::AhoCorasick,
    req: &'a Request,
    parts: Vec<Json>,
    /// Text not yet flushed into a part.
    text: String,
    used: Vec<bool>,
    body_limit: usize,
    /// The inbound body plus the image data written so far.
    size: usize,
}

impl AssetParts<'_> {
    /// Render a non-top-level-string state as compact JSON, as [`Json::text`]
    /// would, searching string values only.
    fn render(&mut self, v: &Json) {
        match v {
            Json::String(s) => match self.names.find(s.as_str()) {
                Some(hit) if hit.start() == 0 && hit.end() == s.len() => {
                    self.image(hit.pattern().as_usize())
                }
                _ => {
                    self.text.push('"');
                    self.split(s, |t| {
                        let quoted = serde_json::to_string(t).unwrap_or_default();
                        quoted[1..quoted.len() - 1].to_owned()
                    });
                    self.text.push('"');
                }
            },
            Json::Array(items) => {
                self.text.push('[');
                for (i, item) in items.iter().enumerate() {
                    if i > 0 {
                        self.text.push(',');
                    }
                    self.render(item);
                }
                self.text.push(']');
            }
            Json::Object(members) => {
                self.text.push('{');
                for (i, (k, v)) in members.iter().enumerate() {
                    if i > 0 {
                        self.text.push(',');
                    }
                    self.text
                        .push_str(&serde_json::to_string(k).unwrap_or_default());
                    self.text.push(':');
                    self.render(v);
                }
                self.text.push('}');
            }
            scalar => self.text.push_str(&scalar.text()),
        }
    }

    /// Append `s` split at every asset name, each name replaced by its image
    /// and the text between them passed through `encode`.
    fn split(&mut self, s: &str, encode: impl Fn(&str) -> String) {
        let mut start = 0;
        for hit in self.names.find_iter(s) {
            self.text.push_str(&encode(&s[start..hit.start()]));
            self.image(hit.pattern().as_usize());
            start = hit.end();
        }
        self.text.push_str(&encode(&s[start..]));
    }

    fn image(&mut self, i: usize) {
        if !self.text.is_empty() {
            let text = std::mem::take(&mut self.text);
            self.parts.push(input_text(&text));
        }
        self.used[i] = true;
        let asset = &self.req.assets[i].1;
        let mime = format_mime(&asset.format);
        self.size = self
            .size
            .saturating_add("data:;base64,".len() + mime.len() + asset.data_base64.len());
        if self.body_limit > 0 && self.size > self.body_limit {
            // Refused once rendering ends; build nothing more.
            return;
        }
        self.parts.push(Json::Object(vec![
            ("type".to_owned(), Json::str("input_image")),
            (
                "image_url".to_owned(),
                Json::str(format!("data:{mime};base64,{}", asset.data_base64)),
            ),
        ]));
    }
}

fn input_text(text: &str) -> Json {
    Json::Object(vec![
        ("type".to_owned(), Json::str("input_text")),
        ("text".to_owned(), Json::str(text)),
    ])
}

/// The string values of a question's instructions and criteria, at any
/// depth. Object keys, including choice options, are not among them.
fn question_texts(q: &Question) -> Vec<&str> {
    fn strings<'a>(v: &'a Json, out: &mut Vec<&'a str>) {
        match v {
            Json::String(s) => out.push(s),
            Json::Array(items) => items.iter().for_each(|i| strings(i, out)),
            Json::Object(members) => members.iter().for_each(|(_, v)| strings(v, out)),
            _ => {}
        }
    }
    let mut texts = Vec::new();
    q.instructions.iter().for_each(|i| strings(i, &mut texts));
    match &q.kind {
        Kind::Predicate { criteria } => criteria
            .iter()
            .flatten()
            .for_each(|(_, rule)| strings(rule, &mut texts)),
        Kind::Choice(options) => options
            .iter()
            .filter_map(|o| o.description.as_ref())
            .for_each(|d| strings(d, &mut texts)),
        Kind::Score(levels) => {
            for l in levels {
                strings(&l.label, &mut texts);
                texts.extend(l.description.as_deref());
            }
        }
        Kind::Box => {}
    }
    texts
}

fn decisions_question_json(q: &Question) -> Json {
    let mut out = Vec::new();
    let instructions_or = |default: &str| {
        q.instructions
            .as_ref()
            .map_or_else(|| default.to_owned(), Json::text)
    };
    let (kind, instructions) = match &q.kind {
        Kind::Predicate { criteria } => {
            let mut parts: Vec<String> = q.instructions.iter().map(Json::text).collect();
            parts.extend(
                criteria
                    .iter()
                    .flatten()
                    .filter(|(_, rule)| !matches!(rule, Json::Null))
                    .map(|(answer, rule)| format!("Answer {answer} when: {}", rule.text())),
            );
            let joined = parts.join("\n\n");
            let instructions = if joined.is_empty() {
                "Is this true of the input?".to_owned()
            } else {
                joined
            };
            ("predicate", instructions)
        }
        Kind::Choice(_) => (
            "choice",
            instructions_or("Which choice best fits the input?"),
        ),
        Kind::Score(_) => ("score", instructions_or("Which level best fits the input?")),
        Kind::Box => ("box", instructions_or("")),
    };
    out.push(("type".to_owned(), Json::str(kind)));
    if let Some(name) = &q.name {
        out.push(("name".to_owned(), Json::str(name.clone())));
    }
    out.push(("instructions".to_owned(), Json::str(instructions)));
    match &q.kind {
        Kind::Predicate { .. } => {}
        Kind::Choice(options) => out.push((
            "choices".to_owned(),
            Json::Array(
                options
                    .iter()
                    .map(|o| {
                        let mut c = vec![("value".to_owned(), o.value.to_json())];
                        if let Some(d) = &o.description {
                            c.push(("description".to_owned(), Json::str(d.text())));
                        }
                        Json::Object(c)
                    })
                    .collect(),
            ),
        )),
        Kind::Score(levels) => out.push((
            "levels".to_owned(),
            Json::Array(
                levels
                    .iter()
                    .map(|l| {
                        let mut level = vec![("label".to_owned(), Json::str(l.label.text()))];
                        if let Some(d) = &l.description {
                            level.push(("description".to_owned(), Json::str(d.clone())));
                        }
                        Json::Object(level)
                    })
                    .collect(),
            ),
        )),
        Kind::Box => {}
    }
    Json::Object(out)
}

// ---------------------------------------------------------------------------
// Answers
// ---------------------------------------------------------------------------

/// One answer, in the position of the question it answers.
pub(crate) enum Answer {
    Predicate(f64),
    Choice {
        choice: ChoiceValue,
        /// `None`, like empty `probabilities`, when the upstream gave none.
        confidence: Option<f64>,
        probabilities: Vec<(ChoiceValue, f64)>,
    },
    Score {
        score: f64,
        confidence: Option<f64>,
        /// `(level index, label, probability)`.
        probabilities: Vec<(i64, Json, f64)>,
    },
    Box {
        /// `{top, bottom, left, right, …}` as the upstream sent it, `None`
        /// when it found no such object.
        found_box: Option<Json>,
        confidence: Option<f64>,
        found: Option<f64>,
    },
    Refusal,
}

/// Token counts a decision upstream reported, in either format.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub(crate) struct DecisionUsage {
    pub input: u32,
    pub output: u32,
    /// Prompt-cache hits, a subset of `input`.
    pub cached: u32,
    /// Raw cache-write count, when the upstream reported one.
    pub cache_write: Option<u32>,
    /// `cache_write` split by cache retention, when reported.
    pub cache_write_ttl: aisix_gateway::CacheCreationTtl,
    /// Reasoning tokens, a subset of `output` (Decisions format only).
    pub reasoning: u32,
    /// The upstream's own total; 0 when it reported none.
    pub upstream_total: u32,
    /// Audio / image breakdowns (Decisions format only).
    pub modality: aisix_gateway::ModalityTokens,
}

fn count(v: &Value, pointer: &str) -> Option<u32> {
    v.pointer(pointer)
        .and_then(Value::as_u64)
        .map(|n| u32::try_from(n).unwrap_or(u32::MAX))
}

/// Usage from a System One response (`usage.input_tokens` /
/// `usage.output_tokens`; OpenRouter adds its cache hits and a `cost`).
pub(crate) fn systemone_usage(body: &Value) -> Option<DecisionUsage> {
    body.get("usage")?;
    Some(DecisionUsage {
        input: count(body, "/usage/input_tokens").unwrap_or(0),
        output: count(body, "/usage/output_tokens").unwrap_or(0),
        cached: count(body, "/usage/input_tokens_details/cached_tokens").unwrap_or(0),
        ..Default::default()
    })
}

/// Usage from the Gemini Developer API Decisions response.
pub(crate) fn gemini_decisions_usage(body: &Value) -> Option<DecisionUsage> {
    body.get("usage")?;
    Some(DecisionUsage {
        input: count(body, "/usage/total_input_tokens").unwrap_or(0),
        output: count(body, "/usage/total_output_tokens").unwrap_or(0),
        upstream_total: count(body, "/usage/total_tokens").unwrap_or(0),
        ..Default::default()
    })
}

/// Usage from a Decisions response.
pub(crate) fn decisions_usage(body: &Value) -> Option<DecisionUsage> {
    body.get("usage")?;
    Some(DecisionUsage {
        input: count(body, "/usage/input_tokens").unwrap_or(0),
        output: count(body, "/usage/output_tokens").unwrap_or(0),
        cached: count(body, "/usage/input_tokens_details/cached_tokens").unwrap_or(0),
        cache_write: count(body, "/usage/input_tokens_details/cache_write_tokens"),
        cache_write_ttl: aisix_gateway::CacheCreationTtl::from_openai_cache_write_details(
            body.pointer("/usage/input_tokens_details/cache_write_tokens_details"),
        ),
        reasoning: count(body, "/usage/output_tokens_details/reasoning_tokens").unwrap_or(0),
        upstream_total: count(body, "/usage/total_tokens").unwrap_or(0),
        modality: aisix_gateway::ModalityTokens::from_openai_details(
            body.pointer("/usage/input_tokens_details"),
            body.pointer("/usage/output_tokens_details"),
        ),
    })
}

const UNEXPECTED: &str = "the decision upstream returned an unexpected decision response";

/// `Err` naming the field when `a.<field>` is absent or fails `ok`.
fn require(
    a: &Value,
    path: &str,
    field: &str,
    want: &str,
    ok: fn(&Value) -> bool,
) -> Result<(), String> {
    match a.get(field) {
        Some(v) if ok(v) => Ok(()),
        _ => Err(format!(
            "{UNEXPECTED}: `{path}.{field}` is missing or not {want}"
        )),
    }
}

fn number_map(v: &Value) -> bool {
    v.as_object()
        .is_some_and(|m| m.values().all(Value::is_number))
}

fn integer(v: &Value) -> bool {
    v.as_i64().is_some()
        || v.as_f64()
            .is_some_and(|f| f.fract() == 0.0 && (i64::MIN as f64..i64::MAX as f64).contains(&f))
}

/// A Decisions response carries `model` and a `usage` with its three counts;
/// the details objects are optional, but typed when present.
fn check_decisions_envelope(body: &Value) -> Result<(), String> {
    if !body.get("model").is_some_and(Value::is_string) {
        return Err(format!("{UNEXPECTED}: `model` is missing or not a string"));
    }
    if !body.get("usage").is_some_and(Value::is_object) {
        return Err(format!("{UNEXPECTED}: `usage` is missing or not an object"));
    }
    let usage = &body["usage"];
    for field in ["input_tokens", "output_tokens", "total_tokens"] {
        require(usage, "usage", field, "an integer", integer)?;
    }
    for (details, fields) in [
        (
            "input_tokens_details",
            &["cached_tokens", "cache_write_tokens"][..],
        ),
        ("output_tokens_details", &["reasoning_tokens"][..]),
    ] {
        let Some(d) = usage.get(details) else {
            continue;
        };
        if !d.is_object() {
            return Err(format!("{UNEXPECTED}: `usage.{details}` is not an object"));
        }
        for field in fields {
            if d.get(field).is_some() {
                require(d, &format!("usage.{details}"), field, "an integer", integer)?;
            }
        }
    }
    Ok(())
}

fn number_or_null(v: &Value) -> bool {
    v.is_number() || v.is_null()
}

/// A box answer's `box` is an object of its four edges, or `null`; its
/// `confidence` may be null or absent beside either.
fn check_box_answer(a: &Value, path: &str) -> Result<(), String> {
    require(a, path, "box", "an object or null", |v| {
        v.is_null() || v.is_object()
    })?;
    if a["box"].is_object() {
        for edge in ["top", "bottom", "left", "right"] {
            require(
                &a["box"],
                &format!("{path}.box"),
                edge,
                "a number",
                Value::is_number,
            )?;
        }
    }
    for field in ["confidence", "found"] {
        if a.get(field).is_some() {
            require(a, path, field, "a number", number_or_null)?;
        }
    }
    Ok(())
}

fn string_or_bool(v: &Value) -> bool {
    v.is_string() || v.is_boolean()
}

/// Every element of the list `a.<field>` checked by `item`.
fn require_list(
    a: &Value,
    path: &str,
    field: &str,
    item: fn(&Value, &str) -> Result<(), String>,
) -> Result<(), String> {
    require(a, path, field, "a list", Value::is_array)?;
    a[field]
        .as_array()
        .into_iter()
        .flatten()
        .enumerate()
        .try_for_each(|(i, p)| item(p, &format!("{path}.{field}[{i}]")))
}

/// A System One answer holds every field its `type` requires. OpenRouter
/// requires only the verdict (`verdict_only`), sending the rest when the
/// provider behind it does, and may refuse a single question.
/// <https://openrouter.ai/docs/guides/features/decisions-schema>
fn check_systemone_answer(a: &Value, path: &str, verdict_only: bool) -> Result<(), String> {
    let need = |field, want, ok| require(a, path, field, want, ok);
    let detail = |field, want, ok| {
        if verdict_only && a.get(field).is_none_or(Value::is_null) {
            Ok(())
        } else {
            need(field, want, ok)
        }
    };
    match a.get("type").and_then(Value::as_str) {
        Some("noul") => need("noul", "a number", Value::is_number),
        Some("choice") => {
            need("choice", "a string", Value::is_string)?;
            detail("confidence", "a number", Value::is_number)?;
            detail("probabilities", "an object of numbers", number_map)
        }
        Some("score") => {
            need("score", "a number", Value::is_number)?;
            detail("confidence", "a number", Value::is_number)?;
            detail("legend", "an object", Value::is_object)?;
            detail("probabilities", "an object of numbers", number_map)
        }
        Some("box") => check_box_answer(a, path),
        Some("refusal") if verdict_only => Ok(()),
        _ => Err(format!(
            "{UNEXPECTED}: `{path}.type` is missing or not one of noul, choice, score, box"
        )),
    }
}

/// A Decisions answer holds every field its `type` requires.
fn check_decisions_answer(a: &Value, path: &str) -> Result<(), String> {
    let need = |field, want, ok| require(a, path, field, want, ok);
    let kind = a.get("type").and_then(Value::as_str);
    if matches!(
        kind,
        Some("predicate" | "choice" | "score" | "box" | "refusal")
    ) {
        need("name", "a string or null", |v| v.is_string() || v.is_null())?;
    }
    match kind {
        Some("predicate") => need("probability", "a number", Value::is_number),
        Some("choice") => {
            need("choice", "a string or boolean", string_or_bool)?;
            require_list(a, path, "probabilities", |p, path| {
                require(p, path, "value", "a string or boolean", string_or_bool)?;
                require(p, path, "probability", "a number", Value::is_number)
            })?;
            need("confidence", "a number", Value::is_number)
        }
        Some("score") => {
            need("score", "a number", Value::is_number)?;
            require_list(a, path, "probabilities", |p, path| {
                require(p, path, "value", "an integer", integer)?;
                require(p, path, "label", "a string", Value::is_string)?;
                require(p, path, "probability", "a number", Value::is_number)
            })?;
            need("confidence", "a number", Value::is_number)
        }
        Some("box") => check_box_answer(a, path),
        Some("refusal") => Ok(()),
        _ => Err(format!(
            "{UNEXPECTED}: `{path}.type` is missing or not one of predicate, choice, score, \
             box, refusal"
        )),
    }
}

/// Read a System One response's answers in the request's question order.
///
/// Every answer the upstream returned must hold the fields its own type
/// requires, or the whole response is an `Err` naming the first one that
/// does not. `verdict_only` is [`check_systemone_answer`]'s.
pub(crate) fn answers_from_systemone(
    body: &Value,
    req: &Request,
    verdict_only: bool,
) -> Result<Vec<Answer>, String> {
    let answers = body
        .get("answers")
        .and_then(Value::as_object)
        .ok_or_else(|| format!("{UNEXPECTED}: `answers` is missing or not an object"))?;
    let keys = systemone_keys(&req.questions);
    let expected_keys: HashSet<&str> = keys.iter().map(String::as_str).collect();
    for (index, (key, answer)) in answers.iter().enumerate() {
        let path = if expected_keys.contains(key.as_str()) {
            format!("answers.{key}")
        } else {
            format!("answers[{index}]")
        };
        check_systemone_answer(answer, &path, verdict_only)?;
    }
    Ok(keys
        .iter()
        .zip(&req.questions)
        .map(|(key, q)| {
            answers
                .get(key)
                .and_then(|a| systemone_answer(q, a))
                .unwrap_or(Answer::Refusal)
        })
        .collect())
}

fn systemone_answer(q: &Question, a: &Value) -> Option<Answer> {
    let f = |key: &str| a.get(key).and_then(Value::as_f64);
    match (&q.kind, a.get("type")?.as_str()?) {
        (Kind::Predicate { .. }, "noul") => Some(Answer::Predicate(f("noul")?)),
        (Kind::Choice(options), "choice") => {
            let typed: HashMap<String, ChoiceValue> = options
                .iter()
                .map(|o| (o.value.key(), o.value.clone()))
                .collect();
            let restore = |key: &str| {
                typed
                    .get(key)
                    .cloned()
                    .unwrap_or_else(|| ChoiceValue::Text(key.to_owned()))
            };
            Some(Answer::Choice {
                choice: restore(a.get("choice")?.as_str()?),
                confidence: f("confidence"),
                probabilities: a
                    .get("probabilities")
                    .and_then(Value::as_object)
                    .into_iter()
                    .flatten()
                    .filter_map(|(k, p)| Some((restore(k), p.as_f64()?)))
                    .collect(),
            })
        }
        (Kind::Score(levels), "score") => {
            let legend = a.get("legend").and_then(Value::as_object);
            let probabilities = a
                .get("probabilities")
                .and_then(Value::as_object)
                .filter(|p| !p.is_empty());
            Some(Answer::Score {
                score: f("score")?,
                confidence: f("confidence"),
                probabilities: probabilities.map_or_else(Vec::new, |probabilities| {
                    levels
                        .iter()
                        .enumerate()
                        .map(|(i, level)| {
                            let key = i.to_string();
                            (
                                i as i64,
                                legend
                                    .and_then(|l| l.get(&key))
                                    .map(Json::from)
                                    .unwrap_or_else(|| level.label.clone()),
                                probabilities
                                    .get(&key)
                                    .and_then(Value::as_f64)
                                    .unwrap_or(0.0),
                            )
                        })
                        .collect()
                }),
            })
        }
        (Kind::Box, "box") => Some(box_answer(a)),
        _ => None,
    }
}

fn box_answer(a: &Value) -> Answer {
    Answer::Box {
        found_box: a.get("box").filter(|b| b.is_object()).map(Json::from),
        confidence: a.get("confidence").and_then(Value::as_f64),
        found: a.get("found").and_then(Value::as_f64),
    }
}

/// Read a Decisions response's answers, matched to questions by position,
/// under the same rule as [`answers_from_systemone`]. Unlike System One, the
/// format also requires `model` and `usage`.
pub(crate) fn answers_from_decisions(body: &Value, req: &Request) -> Result<Vec<Answer>, String> {
    check_decisions_envelope(body)?;
    let answers = body
        .get("answers")
        .and_then(Value::as_array)
        .ok_or_else(|| format!("{UNEXPECTED}: `answers` is missing or not a list"))?;
    for (i, a) in answers.iter().enumerate() {
        check_decisions_answer(a, &format!("answers[{i}]"))?;
    }
    Ok(req
        .questions
        .iter()
        .enumerate()
        .map(|(i, q)| {
            answers
                .get(i)
                .and_then(|a| decisions_answer(q, a))
                .unwrap_or(Answer::Refusal)
        })
        .collect())
}

fn decisions_answer(q: &Question, a: &Value) -> Option<Answer> {
    let f = |v: &Value, key: &str| v.get(key).and_then(Value::as_f64);
    match (&q.kind, a.get("type")?.as_str()?) {
        (Kind::Predicate { .. }, "predicate") => Some(Answer::Predicate(f(a, "probability")?)),
        (Kind::Choice(_), "choice") => Some(Answer::Choice {
            choice: ChoiceValue::from_value(a.get("choice")?)?,
            confidence: Some(f(a, "confidence")?),
            probabilities: a
                .get("probabilities")?
                .as_array()?
                .iter()
                .filter_map(|p| {
                    Some((
                        ChoiceValue::from_value(p.get("value")?)?,
                        f(p, "probability")?,
                    ))
                })
                .collect(),
        }),
        (Kind::Score(levels), "score") => Some(Answer::Score {
            score: f(a, "score")?,
            confidence: Some(f(a, "confidence")?),
            probabilities: a
                .get("probabilities")?
                .as_array()?
                .iter()
                .filter_map(|p| {
                    let value = p
                        .get("value")
                        .and_then(|v| v.as_i64().or_else(|| v.as_f64().map(|f| f as i64)))?;
                    let label = usize::try_from(value)
                        .ok()
                        .and_then(|i| levels.get(i))
                        .map(|l| l.label.clone())
                        .or_else(|| p.get("label").map(Json::from))?;
                    Some((value, label, f(p, "probability")?))
                })
                .collect(),
        }),
        (Kind::Box, "box") => Some(box_answer(a)),
        _ => None,
    }
}

/// Write the response a `/v1/decisions` caller receives.
pub(crate) fn to_decisions_response(
    model: &str,
    req: &Request,
    answers: &[Answer],
    usage: &DecisionUsage,
) -> Json {
    let answers = req
        .questions
        .iter()
        .zip(answers)
        .map(|(q, a)| {
            let name = q.name.clone().map_or(Json::Null, Json::String);
            let entry = |kind: &str, rest: Vec<(&str, Json)>| {
                let mut out = vec![
                    ("type".to_owned(), Json::str(kind)),
                    ("name".to_owned(), name.clone()),
                ];
                out.extend(rest.into_iter().map(|(k, v)| (k.to_owned(), v)));
                Json::Object(out)
            };
            match (&q.kind, a) {
                (Kind::Predicate { .. }, Answer::Predicate(p)) => {
                    entry("predicate", vec![("probability", Json::number(*p))])
                }
                (
                    Kind::Choice(options),
                    Answer::Choice {
                        choice,
                        confidence,
                        probabilities,
                    },
                ) => {
                    let by_key: HashMap<String, f64> =
                        probabilities.iter().map(|(v, p)| (v.key(), *p)).collect();
                    entry(
                        "choice",
                        vec![
                            ("choice", choice.to_json()),
                            (
                                "probabilities",
                                Json::Array(
                                    options
                                        .iter()
                                        // Zeros would read as reported.
                                        .filter(|_| !probabilities.is_empty())
                                        .map(|o| {
                                            Json::Object(vec![
                                                ("value".to_owned(), o.value.to_json()),
                                                (
                                                    "probability".to_owned(),
                                                    Json::number(
                                                        by_key
                                                            .get(&o.value.key())
                                                            .copied()
                                                            .unwrap_or(0.0),
                                                    ),
                                                ),
                                            ])
                                        })
                                        .collect(),
                                ),
                            ),
                            ("confidence", confidence.map_or(Json::Null, Json::number)),
                        ],
                    )
                }
                (
                    Kind::Score(levels),
                    Answer::Score {
                        score,
                        confidence,
                        probabilities,
                    },
                ) => {
                    let by_index: HashMap<i64, f64> =
                        probabilities.iter().map(|(i, _, p)| (*i, *p)).collect();
                    entry(
                        "score",
                        vec![
                            ("score", Json::number(*score)),
                            (
                                "probabilities",
                                Json::Array(
                                    levels
                                        .iter()
                                        .enumerate()
                                        .filter(|_| !probabilities.is_empty())
                                        .map(|(i, l)| {
                                            Json::Object(vec![
                                                (
                                                    "value".to_owned(),
                                                    Json::Number((i as u64).into()),
                                                ),
                                                ("label".to_owned(), Json::str(l.label.text())),
                                                (
                                                    "probability".to_owned(),
                                                    Json::number(
                                                        by_index
                                                            .get(&(i as i64))
                                                            .copied()
                                                            .unwrap_or(0.0),
                                                    ),
                                                ),
                                            ])
                                        })
                                        .collect(),
                                ),
                            ),
                            ("confidence", confidence.map_or(Json::Null, Json::number)),
                        ],
                    )
                }
                (
                    Kind::Box,
                    Answer::Box {
                        found_box,
                        confidence,
                        found,
                    },
                ) => {
                    let mut rest = vec![
                        ("box", found_box.clone().unwrap_or(Json::Null)),
                        ("confidence", confidence.map_or(Json::Null, Json::number)),
                    ];
                    if let Some(found) = found {
                        rest.push(("found", Json::number(*found)));
                    }
                    entry("box", rest)
                }
                _ => entry("refusal", vec![]),
            }
        })
        .collect();
    let n = |v: u32| Json::Number(u64::from(v).into());
    Json::Object(vec![
        ("model".to_owned(), Json::str(model)),
        ("answers".to_owned(), Json::Array(answers)),
        (
            "usage".to_owned(),
            Json::Object(vec![
                ("input_tokens".to_owned(), n(usage.input)),
                (
                    "input_tokens_details".to_owned(),
                    Json::Object(vec![
                        ("cached_tokens".to_owned(), n(usage.cached)),
                        (
                            "cache_write_tokens".to_owned(),
                            n(usage.cache_write.unwrap_or(0)),
                        ),
                    ]),
                ),
                ("output_tokens".to_owned(), n(usage.output)),
                (
                    "output_tokens_details".to_owned(),
                    Json::Object(vec![("reasoning_tokens".to_owned(), n(usage.reasoning))]),
                ),
                (
                    "total_tokens".to_owned(),
                    n(usage.input.saturating_add(usage.output)),
                ),
            ]),
        ),
    ])
}

/// Write the response a `/v1/systemone` caller receives.
pub(crate) fn to_systemone_response(
    model: &str,
    req: &Request,
    answers: &[Answer],
    usage: &DecisionUsage,
) -> Json {
    let answers = systemone_keys(&req.questions)
        .into_iter()
        .zip(answers)
        .filter_map(|(key, a)| {
            let answer = match a {
                Answer::Predicate(p) => vec![
                    ("type".to_owned(), Json::str("noul")),
                    ("noul".to_owned(), Json::number(*p)),
                ],
                Answer::Choice {
                    choice,
                    confidence,
                    probabilities,
                } => vec![
                    ("type".to_owned(), Json::str("choice")),
                    ("choice".to_owned(), Json::str(choice.key())),
                    (
                        "confidence".to_owned(),
                        confidence.map_or(Json::Null, Json::number),
                    ),
                    (
                        "probabilities".to_owned(),
                        Json::Object(
                            probabilities
                                .iter()
                                .map(|(v, p)| (v.key(), Json::number(*p)))
                                .collect(),
                        ),
                    ),
                ],
                Answer::Score {
                    score,
                    confidence,
                    probabilities,
                } => vec![
                    ("type".to_owned(), Json::str("score")),
                    ("score".to_owned(), Json::number(*score)),
                    (
                        "confidence".to_owned(),
                        confidence.map_or(Json::Null, Json::number),
                    ),
                    (
                        "legend".to_owned(),
                        Json::Object(
                            probabilities
                                .iter()
                                .map(|(i, label, _)| (i.to_string(), label.clone()))
                                .collect(),
                        ),
                    ),
                    (
                        "probabilities".to_owned(),
                        Json::Object(
                            probabilities
                                .iter()
                                .map(|(i, _, p)| (i.to_string(), Json::number(*p)))
                                .collect(),
                        ),
                    ),
                ],
                Answer::Box {
                    found_box,
                    confidence,
                    found,
                } => {
                    let mut answer = vec![
                        ("type".to_owned(), Json::str("box")),
                        ("box".to_owned(), found_box.clone().unwrap_or(Json::Null)),
                    ];
                    if let Some(confidence) = confidence {
                        answer.push(("confidence".to_owned(), Json::number(*confidence)));
                    }
                    if let Some(found) = found {
                        answer.push(("found".to_owned(), Json::number(*found)));
                    }
                    answer
                }
                Answer::Refusal => return None,
            };
            Some((key, Json::Object(answer)))
        })
        .collect();
    let n = |v: u32| Json::Number(u64::from(v).into());
    Json::Object(vec![
        ("model".to_owned(), Json::str(model)),
        ("answers".to_owned(), Json::Object(answers)),
        (
            "usage".to_owned(),
            Json::Object(vec![
                ("input_tokens".to_owned(), n(usage.input)),
                ("output_tokens".to_owned(), n(usage.output)),
            ]),
        ),
    ])
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn parse(s: &str) -> Json {
        serde_json::from_str(s).unwrap()
    }

    fn to_value(j: &Json) -> Value {
        serde_json::to_value(j).unwrap()
    }

    #[test]
    fn ordered_json_round_trips_member_order() {
        let src = r#"{"z":1,"a":[true,null,"x"],"m":{"y":2.5,"b":"c"}}"#;
        assert_eq!(serde_json::to_string(&parse(src)).unwrap(), src);
    }

    #[test]
    fn question_order_survives_both_directions() {
        // Keys deliberately out of alphabetical order: a sorted map would
        // reorder the Decisions questions and their answers.
        let req = parse_systemone_request(&parse(
            r#"{"state":"s","questions":{
                "zeta":{"type":"noul","instructions":"Z?"},
                "alpha":{"type":"choice","criteria":{"b":"B","a":null}}}}"#,
        ))
        .unwrap();
        let out = to_value(&to_decisions_request("gpt-x", &req, 0, 0).unwrap());
        assert_eq!(out["questions"][0]["name"], "zeta");
        assert_eq!(out["questions"][1]["name"], "alpha");
        assert_eq!(
            out["questions"][1]["choices"],
            json!([{"value":"b","description":"B"},{"value":"a"}])
        );
    }

    #[test]
    fn noul_criteria_fold_into_predicate_instructions() {
        let req = parse_systemone_request(&parse(
            r#"{"state":{"ticket":1},"questions":{
                "q":{"type":"noul","instructions":"Is it urgent?",
                     "criteria":{"true":"outage","false":null}},
                "bare":{"type":"noul","criteria":{"true":null}}}}"#,
        ))
        .unwrap();
        let out = to_value(&to_decisions_request("m", &req, 0, 0).unwrap());
        assert_eq!(out["input"], r#"{"ticket":1}"#);
        assert_eq!(
            out["questions"][0]["instructions"],
            "Is it urgent?\n\nAnswer true when: outage"
        );
        assert_eq!(
            out["questions"][1]["instructions"],
            "Is this true of the input?"
        );
    }

    #[test]
    fn duplicate_or_missing_names_fall_back_to_positions() {
        let req = parse_decisions_request(&parse(
            r#"{"input":[{"role":"user","content":[{"type":"input_text","text":"a"},
                         {"type":"input_text","text":"b"}]},{"role":"user","content":"c"}],
               "questions":[{"type":"predicate","name":"x","instructions":"P?"},
                            {"type":"predicate","instructions":"Q?"}]}"#,
        ))
        .unwrap();
        let out = to_value(&to_systemone_request("jev", &req, &Images::default()).unwrap());
        assert_eq!(out["state"], "a\n\nb\n\nc");
        assert_eq!(
            out["questions"],
            json!({"0":{"type":"noul","instructions":"P?"},"1":{"type":"noul","instructions":"Q?"}})
        );
        let answers = answers_from_systemone(
            &json!({"answers":{"1":{"type":"noul","noul":0.25}}}),
            &req,
            false,
        )
        .unwrap();
        let resp = to_value(&to_decisions_response(
            "alias",
            &req,
            &answers,
            &DecisionUsage::default(),
        ));
        assert_eq!(resp["answers"][0], json!({"type":"refusal","name":"x"}));
        assert_eq!(
            resp["answers"][1],
            json!({"type":"predicate","name":null,"probability":0.25})
        );
    }

    #[test]
    fn boolean_choices_travel_as_keys_and_come_back_typed() {
        let req = parse_decisions_request(&parse(
            r#"{"input":"x","questions":[{"type":"choice","name":"ok","instructions":"OK?",
                 "choices":[{"value":true,"description":"yes"},{"value":false}]}]}"#,
        ))
        .unwrap();
        let out = to_value(&to_systemone_request("jev", &req, &Images::default()).unwrap());
        assert_eq!(
            out["questions"]["ok"]["criteria"],
            json!({"true":"yes","false":null})
        );
        let answers = answers_from_systemone(
            &json!({"answers":{"ok":{"type":"choice","choice":"false","confidence":0.9,
                    "probabilities":{"true":0.1,"false":0.9}}}}),
            &req,
            false,
        )
        .unwrap();
        let resp = to_value(&to_decisions_response(
            "alias",
            &req,
            &answers,
            &DecisionUsage::default(),
        ));
        assert_eq!(resp["answers"][0]["choice"], json!(false));
        assert_eq!(
            resp["answers"][0]["probabilities"],
            json!([{"value":true,"probability":0.1},{"value":false,"probability":0.9}])
        );
    }

    #[test]
    fn a_boolean_colliding_with_a_string_choice_is_refused() {
        let err = parse_decisions_request(&parse(
            r#"{"input":"x","questions":[{"type":"choice","instructions":"?",
                 "choices":[{"value":true},{"value":"true"}]}]}"#,
        ))
        .err()
        .unwrap();
        assert!(err.contains("unique"), "{err}");
    }

    #[test]
    fn score_levels_round_trip_through_criteria_and_legend() {
        let req = parse_decisions_request(&parse(
            r#"{"input":"x","questions":[{"type":"score","name":"sev","instructions":"How bad?",
                 "levels":[{"label":"low","description":"cosmetic"},{"label":"mid"},{"label":"high"}]}]}"#,
        ))
        .unwrap();
        let out = to_value(&to_systemone_request("jev", &req, &Images::default()).unwrap());
        assert_eq!(
            out["questions"]["sev"]["criteria"],
            json!(["low: cosmetic", "mid", "high"])
        );
        let answers = answers_from_systemone(
            &json!({"answers":{"sev":{"type":"score","score":1.9,"confidence":0.8,
                    "legend":{"0":"low: cosmetic","1":"mid","2":"high"},
                    "probabilities":{"1":0.1,"2":0.9}}}}),
            &req,
            false,
        )
        .unwrap();
        let resp = to_value(&to_decisions_response(
            "alias",
            &req,
            &answers,
            &DecisionUsage::default(),
        ));
        assert_eq!(
            resp["answers"][0]["probabilities"],
            json!([{"value":0,"label":"low","probability":0.0},
                   {"value":1,"label":"mid","probability":0.1},
                   {"value":2,"label":"high","probability":0.9}])
        );
        let sparse = json!({"answers":{"sev":{"type":"score","score":1,"probabilities":{}}}});
        let answers = answers_from_systemone(&sparse, &req, true).unwrap();
        assert!(
            matches!(&answers[0], Answer::Score { probabilities, .. } if probabilities.is_empty())
        );
    }

    #[test]
    fn decisions_answers_map_back_to_systemone_keys_and_drop_refusals() {
        let req = parse_systemone_request(&parse(
            r#"{"state":"s","questions":{
                "bug":{"type":"noul","instructions":"Bug?"},
                "team":{"type":"choice","criteria":{"billing":null,"eng":null}},
                "sev":{"type":"score","criteria":[{"rank":"low"},"high"]}}}"#,
        ))
        .unwrap();
        let body = json!({"model":"gpt-x","answers":[
            {"type":"refusal","name":"bug"},
            {"type":"choice","name":"team","choice":"eng","confidence":1.0,
             "probabilities":[{"value":"billing","probability":0.0},{"value":"eng","probability":1.0}]},
            {"type":"score","name":"sev","score":0.2,"confidence":0.7,
             "probabilities":[{"value":0,"label":"{\"rank\":\"low\"}","probability":0.8},
                              {"value":1,"label":"high","probability":0.2}]}],
            "usage":{"input_tokens":10,"output_tokens":2,"total_tokens":12}});
        let answers = answers_from_decisions(&body, &req).unwrap();
        let usage = decisions_usage(&body).unwrap();
        let resp = to_value(&to_systemone_response("alias", &req, &answers, &usage));
        assert_eq!(
            resp,
            json!({"model":"alias","answers":{
                "team":{"type":"choice","choice":"eng","confidence":1.0,
                        "probabilities":{"billing":0.0,"eng":1.0}},
                "sev":{"type":"score","score":0.2,"confidence":0.7,
                       "legend":{"0":{"rank":"low"},"1":"high"},
                       "probabilities":{"0":0.8,"1":0.2}}},
                "usage":{"input_tokens":10,"output_tokens":2}})
        );
    }

    /// A field the answer's own type requires is not optional: its absence
    /// fails the whole response. Only an absent answer, or one of another
    /// question type, is a refusal.
    #[test]
    fn an_answer_missing_a_required_field_fails_the_response() {
        let usage = || json!({"input_tokens":1,"output_tokens":1,"total_tokens":2});
        let req = parse_systemone_request(&parse(
            r#"{"state":"s","questions":{
                "bug":{"type":"noul","instructions":"Bug?"},
                "team":{"type":"choice","criteria":{"billing":null,"eng":null}},
                "sev":{"type":"score","criteria":["low","high"]}}}"#,
        ))
        .unwrap();
        let choice = json!({"type":"choice","choice":"eng","confidence":1.0,
            "probabilities":{"billing":0.0,"eng":1.0}});
        let score = json!({"type":"score","score":1.0,"confidence":0.9,
            "legend":{"0":"low","1":"high"},"probabilities":{"0":0.1,"1":0.9}});
        let with = |team: &Value, sev: &Value| {
            answers_from_systemone(
                &json!({"answers":{"bug":{"type":"noul","noul":0.5},"team":team,"sev":sev}}),
                &req,
                false,
            )
        };
        assert!(with(&choice, &score).is_ok());
        for (field, team, sev) in [
            ("answers.team.confidence", "confidence", ""),
            ("answers.team.probabilities", "probabilities", ""),
            ("answers.team.choice", "choice", ""),
            ("answers.sev.probabilities", "", "probabilities"),
            ("answers.sev.legend", "", "legend"),
            ("answers.sev.score", "", "score"),
        ] {
            let (mut c, mut sc) = (choice.clone(), score.clone());
            c.as_object_mut().unwrap().shift_remove(team);
            sc.as_object_mut().unwrap().shift_remove(sev);
            let err = with(&c, &sc)
                .err()
                .unwrap_or_else(|| panic!("{field} accepted"));
            assert!(err.contains(UNEXPECTED) && err.contains(field), "{err}");
        }
        let bad_type = with(&json!({"type":"verdict"}), &score).err().unwrap();
        assert!(bad_type.contains("answers.team.type"), "{bad_type}");
        let unknown_key = answers_from_systemone(
            &json!({"answers": {"diagnostic marker": {"type":"choice"}}}),
            &req,
            false,
        )
        .err()
        .unwrap();
        assert!(unknown_key.contains("answers[0].choice"), "{unknown_key}");
        assert!(!unknown_key.contains("diagnostic marker"));

        // An absent answer and a type mismatch stay refusals.
        let answers = answers_from_systemone(
            &json!({"answers":{"team":{"type":"noul","noul":0.5},"sev":score}}),
            &req,
            false,
        )
        .unwrap();
        assert!(matches!(answers[0], Answer::Refusal));
        assert!(matches!(answers[1], Answer::Refusal));
        assert!(matches!(answers[2], Answer::Score { .. }));

        let dreq = parse_decisions_request(&parse(
            r#"{"input":"x","questions":[
                {"type":"predicate","name":"bug","instructions":"Bug?"},
                {"type":"choice","name":"team","instructions":"?",
                 "choices":[{"value":"billing"},{"value":"eng"}]},
                {"type":"score","name":"sev","instructions":"?",
                 "levels":[{"label":"low"},{"label":"high"}]}]}"#,
        ))
        .unwrap();
        let dchoice = json!({"type":"choice","name":"team","choice":"eng","confidence":1.0,
            "probabilities":[{"value":"billing","probability":0.0},{"value":"eng","probability":1.0}]});
        let dscore = json!({"type":"score","name":"sev","score":1.0,"confidence":0.9,
            "probabilities":[{"value":0,"label":"low","probability":0.1},
                             {"value":1,"label":"high","probability":0.9}]});
        let dwith = |team: &Value, sev: &Value| {
            answers_from_decisions(
                &json!({"model":"gpt-x","usage":usage(),
                        "answers":[{"type":"predicate","name":"bug","probability":0.5},team,sev]}),
                &dreq,
            )
        };
        assert!(dwith(&dchoice, &dscore).is_ok());
        for (field, team, sev) in [
            ("answers[1].confidence", "confidence", ""),
            ("answers[1].probabilities", "probabilities", ""),
            ("answers[1].name", "name", ""),
            ("answers[2].confidence", "", "confidence"),
            ("answers[2].score", "", "score"),
        ] {
            let (mut c, mut sc) = (dchoice.clone(), dscore.clone());
            c.as_object_mut().unwrap().shift_remove(team);
            sc.as_object_mut().unwrap().shift_remove(sev);
            let err = dwith(&c, &sc)
                .err()
                .unwrap_or_else(|| panic!("{field} accepted"));
            assert!(err.contains(field), "{err}");
        }
        let mut no_label = dscore.clone();
        no_label["probabilities"][1]
            .as_object_mut()
            .unwrap()
            .shift_remove("label");
        let err = dwith(&dchoice, &no_label).err().unwrap();
        assert!(err.contains("answers[2].probabilities[1].label"), "{err}");

        let answers = answers_from_decisions(
            &json!({"model":"gpt-x","usage":usage(),
                    "answers":[{"type":"refusal","name":"bug"},
                               {"type":"predicate","name":"team","probability":0.5}]}),
            &dreq,
        )
        .unwrap();
        assert!(answers.iter().all(|a| matches!(a, Answer::Refusal)));

        // A whole-number float is an integer level.
        let mut float_value = dscore.clone();
        float_value["probabilities"][1]["value"] = json!(1.0);
        assert!(dwith(&dchoice, &float_value).is_ok());
        float_value["probabilities"][1]["value"] = json!(1e20);
        assert!(dwith(&dchoice, &float_value).is_err());

        // No answers at all is not N refusals.
        for body in [json!({}), json!({"answers": []})] {
            let err = answers_from_systemone(&body, &req, false).err().unwrap();
            assert!(err.contains("`answers`"), "{err}");
        }
        for body in [
            json!({"model":"gpt-x","usage":usage()}),
            json!({"model":"gpt-x","usage":usage(),"answers": {}}),
        ] {
            let err = answers_from_decisions(&body, &dreq).err().unwrap();
            assert!(err.contains("`answers`"), "{err}");
        }

        // A Decisions response also needs `model` and the three usage counts;
        // the details objects are optional.
        let ok = json!({"model":"gpt-x","usage":usage(),"answers":[]});
        assert!(answers_from_decisions(&ok, &dreq).is_ok());
        for (path, field) in [
            ("", "model"),
            ("", "usage"),
            ("usage", "input_tokens"),
            ("usage", "output_tokens"),
            ("usage", "total_tokens"),
        ] {
            let mut body = ok.clone();
            let target = if path.is_empty() {
                &mut body
            } else {
                &mut body[path]
            };
            target.as_object_mut().unwrap().shift_remove(field);
            let err = answers_from_decisions(&body, &dreq).err().unwrap();
            assert!(
                err.contains(&format!("`{field}`")) || err.contains(&format!(".{field}`")),
                "{err}"
            );
        }
        let mut bad_details = ok.clone();
        bad_details["usage"]["input_tokens_details"] = json!({"cached_tokens":"many"});
        let err = answers_from_decisions(&bad_details, &dreq).err().unwrap();
        assert!(
            err.contains("usage.input_tokens_details.cached_tokens"),
            "{err}"
        );
    }

    #[test]
    fn a_repeated_question_name_is_one_question_and_keeps_its_name() {
        let req = parse_systemone_request(&parse(
            r#"{"state":"s","questions":{"q":{"type":"noul","instructions":"old"},
                "r":{"type":"noul","instructions":"R?"},"q":{"type":"noul","instructions":"new"}}}"#,
        ))
        .unwrap();
        let out = to_value(&to_decisions_request("gpt", &req, 0, 0).unwrap());
        assert_eq!(
            out["questions"],
            json!([{"type":"predicate","name":"r","instructions":"R?"},
                   {"type":"predicate","name":"q","instructions":"new"}])
        );
    }

    #[test]
    fn with_model_replaces_every_model_member() {
        let doc = parse(r#"{"model":"a","x":1,"model":"b"}"#);
        assert_eq!(
            serde_json::to_string(&doc.with_model("up")).unwrap(),
            r#"{"x":1,"model":"up"}"#
        );
    }

    #[test]
    fn lossy_requests_are_refused_rather_than_degraded() {
        let sid = parse_decisions_request(&parse(
            r#"{"input":"x","safety_identifier":"u1","questions":[{"type":"predicate","instructions":"?"}]}"#,
        ))
        .unwrap();
        assert!(to_systemone_request("jev", &sid, &Images::default())
            .unwrap_err()
            .contains("safety_identifier"));

        let single = parse_systemone_request(&parse(
            r#"{"state":"x","questions":{"c":{"type":"choice","criteria":{"only":null}}}}"#,
        ))
        .unwrap();
        assert!(to_decisions_request("gpt", &single, 0, 0)
            .unwrap_err()
            .to_string()
            .contains("at least 2"));
    }

    const OPTED_IN: Images<'static> = Images {
        opted_in: true,
        fetched: None,
    };

    fn image_request(content: &str, questions: &str) -> Request {
        parse_decisions_request(&parse(&format!(
            r#"{{"input":[{{"role":"user","content":{content}}}],"questions":{questions}}}"#
        )))
        .unwrap()
    }

    const PREDICATE: &str = r#"[{"type":"predicate","instructions":"Cat?"}]"#;

    #[test]
    fn a_repeated_question_name_is_one_question_the_last_spelling_winning() {
        let req = parse_systemone_request(&parse(
            r#"{"state":"s","questions":{
                "a":{"type":"noul","instructions":"first"},
                "b":{"type":"noul","instructions":"b"},
                "a":{"type":"noul","instructions":"last"},
                "c":{"type":"noul","instructions":"c"}}}"#,
        ))
        .unwrap();
        let asked: Vec<_> = req
            .questions
            .iter()
            .map(|q| {
                (
                    q.name.as_deref().unwrap(),
                    q.instructions.as_ref().unwrap().text(),
                )
            })
            .collect();
        assert_eq!(
            asked,
            [("b", "b".into()), ("a", "last".into()), ("c", "c".into())]
        );
    }

    #[test]
    fn images_become_named_assets_in_their_place() {
        let req = image_request(
            r#"[{"type":"input_text","text":"first"},
                {"type":"input_image","image_url":"data:image/png;base64,iVBO-_w","detail":"high"},
                {"type":"input_text","text":"then"},
                {"type":"input_image","image_url":"DATA:Image/JPEG;BASE64,/9j/"},
                {"type":"input_image","image_url":"data:image/png;base64,iVBO+/w=="}]"#,
            PREDICATE,
        );
        let out = to_value(&to_systemone_request("jev", &req, &OPTED_IN).unwrap());
        // The repeat (URL-safe and standard spellings of one image) shares
        // the first one's asset and name.
        assert_eq!(
            out["state"],
            "first\n\naisix_image_1\n\nthen\n\naisix_image_2\n\naisix_image_1"
        );
        assert_eq!(
            out["assets"],
            json!({
                "aisix_image_1": {"type":"image","format":"png","data_base64":"iVBO+/w="},
                "aisix_image_2": {"type":"image","format":"jpg","data_base64":"/9j/"},
            })
        );
    }

    #[test]
    fn image_names_share_the_width_of_the_image_count() {
        let parts: Vec<String> = (0..10)
            .map(|i| {
                format!(r#"{{"type":"input_image","image_url":"data:image/gif;base64,R0lG{i}A"}}"#)
            })
            .collect();
        let req = image_request(&format!("[{}]", parts.join(",")), PREDICATE);
        let out = to_value(&to_systemone_request("jev", &req, &OPTED_IN).unwrap());
        let assets = out["assets"].as_object().unwrap();
        let names: Vec<_> = (1..=10).map(|i| format!("aisix_image_{i:02}")).collect();
        assert_eq!(
            assets.keys().collect::<Vec<_>>(),
            names.iter().collect::<Vec<_>>()
        );
        // No gateway format check: the upstream decides about a GIF.
        assert_eq!(assets["aisix_image_01"]["format"], "gif");
    }

    #[test]
    fn images_and_box_questions_need_the_opt_in_header() {
        let image = image_request(
            r#"[{"type":"input_image","image_url":"data:image/png;base64,AAAA"}]"#,
            PREDICATE,
        );
        let boxq = parse_decisions_request(&parse(
            r#"{"input":"x","questions":[{"type":"box","name":"mug","instructions":"the mug"}]}"#,
        ))
        .unwrap();
        for req in [&image, &boxq] {
            let err = to_systemone_request("jev", req, &Images::default()).unwrap_err();
            assert!(err.contains("TypeSafe-Danger-Zone-Images: true"), "{err}");
            assert!(to_systemone_request("jev", req, &OPTED_IN).is_ok());
        }
        // The header gate is reported before what is wrong with a part.
        let file = image_request(r#"[{"type":"input_image","file_id":"file-1"}]"#, PREDICATE);
        let err = to_systemone_request("jev", &file, &Images::default()).unwrap_err();
        assert!(err.contains("TypeSafe-Danger-Zone-Images"), "{err}");

        let mut headers = axum::http::HeaderMap::new();
        assert!(!Images::opted_in(&headers));
        headers.insert("typesafe-danger-zone-images", " TRUE ".parse().unwrap());
        assert!(Images::opted_in(&headers));
        headers.insert("typesafe-danger-zone-images", "yes".parse().unwrap());
        assert!(!Images::opted_in(&headers));
    }

    #[test]
    fn an_image_part_that_cannot_be_an_asset_is_refused() {
        for (content, want) in [
            (r#"[{"type":"input_image","file_id":"file-1"}]"#, "file_id"),
            (
                r#"[{"type":"input_image","image_url":{"url":"data:image/png;base64,AA"}}]"#,
                "file_id",
            ),
            (
                r#"[{"type":"input_image","image_url":"data:image/png,AAAA"}]"#,
                "base64",
            ),
            (
                r#"[{"type":"input_image","image_url":"data:image/png;base64,A*A"}]"#,
                "base64",
            ),
            (
                r#"[{"type":"input_image","image_url":"data:image/png;base64,AAAAA="}]"#,
                "base64",
            ),
            (
                r#"[{"type":"input_image","image_url":"ftp://h/x.png"}]"#,
                "http(s)",
            ),
        ] {
            let req = image_request(content, PREDICATE);
            let err = to_systemone_request("jev", &req, &OPTED_IN).unwrap_err();
            assert!(
                err.contains("input[0].content[0]") && err.contains(want),
                "{content}: {err}"
            );
        }
        // Not downloaded (media fetch off): refused, naming the part.
        let remote = image_request(
            r#"[{"type":"input_image","image_url":"https://example.com/cat.png"}]"#,
            PREDICATE,
        );
        assert_eq!(remote_images(&remote).len(), 1);
        let err = to_systemone_request("jev", &remote, &OPTED_IN).unwrap_err();
        assert!(err.contains("did not download"), "{err}");
    }

    #[test]
    fn systemone_assets_become_input_images_where_the_state_names_them() {
        let req = parse_systemone_request(&parse(
            r#"{"state":"compare photo_a with photo_ab, then photo_a again",
                "assets":{"photo_a":{"format":"jpg","data_base64":"/9j/"},
                          "photo_ab":{"type":"image","format":"png","data_base64":"iVBO"}},
                "questions":{"same":{"type":"noul","instructions":"Same object?"}}}"#,
        ))
        .unwrap();
        let out = to_value(&to_decisions_request("gpt", &req, 0, 0).unwrap());
        let img = |url: &str| json!({"type":"input_image","image_url":url});
        let text = |t: &str| json!({"type":"input_text","text":t});
        assert_eq!(
            out["input"],
            json!([{"role":"user","content":[
                text("compare "),
                img("data:image/jpeg;base64,/9j/"),
                text(" with "),
                img("data:image/png;base64,iVBO"),
                text(", then "),
                img("data:image/jpeg;base64,/9j/"),
                text(" again"),
            ]}])
        );

        let exact = parse_systemone_request(&parse(
            r#"{"state":"p","assets":{"p":{"format":"webp","data_base64":"UklG"}},
                "questions":{"q":{"type":"noul","instructions":"?"}}}"#,
        ))
        .unwrap();
        let out = to_value(&to_decisions_request("gpt", &exact, 0, 0).unwrap());
        assert_eq!(
            out["input"],
            json!([{"role":"user","content":[img("data:image/webp;base64,UklG")]}])
        );
    }

    #[test]
    fn an_object_state_names_assets_in_its_string_values_only() {
        let req = parse_systemone_request(&parse(
            r#"{"state":{"cat":"cat","rows":[1,["see cat \"here\"",{"cat":null}]]},
                "assets":{"cat":{"format":"png","data_base64":"iVBO"}},
                "questions":{"q":{"type":"noul","instructions":"?"}}}"#,
        ))
        .unwrap();
        let out = to_value(&to_decisions_request("gpt", &req, 0, 0).unwrap());
        let img = json!({"type":"input_image","image_url":"data:image/png;base64,iVBO"});
        let text = |t: &str| json!({"type":"input_text","text":t});
        assert_eq!(
            out["input"],
            json!([{"role":"user","content":[
                text(r#"{"cat":"#),
                img,
                text(r#","rows":[1,["see "#),
                img,
                text(r#" \"here\"",{"cat":null}]]}"#),
            ]}])
        );

        let key_only = parse_systemone_request(&parse(
            r#"{"state":{"cat":"a dog"},
                "assets":{"cat":{"format":"png","data_base64":"iVBO"}},
                "questions":{"q":{"type":"noul","instructions":"?"}}}"#,
        ))
        .unwrap();
        let err = to_decisions_request("gpt", &key_only, 0, 0)
            .unwrap_err()
            .to_string();
        assert!(
            err.contains("`cat`") && err.contains("not referenced"),
            "{err}"
        );
    }

    #[test]
    fn systemone_assets_a_question_names_or_nothing_names_are_refused() {
        // A string value anywhere in a question's instructions or criteria.
        for question in [
            r#"{"type":"choice","criteria":{"like":"as in img1","other":null}}"#,
            r#"{"type":"noul","instructions":{"hint":["see img1"]}}"#,
            r#"{"type":"score","criteria":["low","img1"]}"#,
        ] {
            let in_question = parse_systemone_request(&parse(&format!(
                r#"{{"state":"see img1","assets":{{"img1":{{"format":"png","data_base64":"iVBO"}}}},
                    "questions":{{"q":{question}}}}}"#
            )))
            .unwrap();
            let err = to_decisions_request("gpt", &in_question, 0, 0)
                .unwrap_err()
                .to_string();
            assert!(
                err.contains("`img1`") && err.contains("question"),
                "{question}: {err}"
            );
        }

        // Object keys are not references: a choice option or an instructions
        // key naming an asset stays text.
        let key_only = |state: &str| {
            parse_systemone_request(&parse(&format!(
                r#"{{"state":"{state}","assets":{{"img1":{{"format":"png","data_base64":"iVBO"}}}},
                    "questions":{{"q":{{"type":"choice","instructions":{{"img1":"pick"}},
                    "criteria":{{"like img1":null,"other":null}}}}}}}}"#
            )))
            .unwrap()
        };
        let out = to_value(&to_decisions_request("gpt", &key_only("see img1"), 0, 0).unwrap());
        assert_eq!(
            out["questions"][0]["choices"][0]["value"], "like img1",
            "{out}"
        );
        let err = to_decisions_request("gpt", &key_only("no image"), 0, 0)
            .unwrap_err()
            .to_string();
        assert!(
            err.contains("`img1`") && err.contains("not referenced"),
            "{err}"
        );

        let unreferenced = parse_systemone_request(&parse(
            r#"{"state":"see img1","assets":{"img1":{"format":"png","data_base64":"iVBO"},
                "img2":{"format":"png","data_base64":"iVBO"}},
                "questions":{"q":{"type":"noul","instructions":"?"}}}"#,
        ))
        .unwrap();
        let err = to_decisions_request("gpt", &unreferenced, 0, 0)
            .unwrap_err()
            .to_string();
        assert!(
            err.contains("`img2`") && err.contains("not referenced"),
            "{err}"
        );
    }

    #[test]
    fn box_questions_and_answers_convert_both_ways() {
        let dreq = parse_decisions_request(&parse(
            r#"{"input":"x","questions":[{"type":"box","name":"mug","instructions":"the mug"}]}"#,
        ))
        .unwrap();
        let out = to_value(&to_systemone_request("jev", &dreq, &OPTED_IN).unwrap());
        assert_eq!(
            out["questions"],
            json!({"mug":{"type":"box","instructions":"the mug"}})
        );
        let answers = answers_from_systemone(
            &json!({"answers":{"mug":{"type":"box","confidence":0.8,"found":0.9,
                "box":{"top":0.1,"bottom":0.5,"left":0.2,"right":0.6,"unit":"ratio"}}}}),
            &dreq,
            false,
        )
        .unwrap();
        let resp = to_value(&to_decisions_response(
            "alias",
            &dreq,
            &answers,
            &DecisionUsage::default(),
        ));
        assert_eq!(
            resp["answers"][0],
            json!({"type":"box","name":"mug","confidence":0.8,"found":0.9,
                   "box":{"top":0.1,"bottom":0.5,"left":0.2,"right":0.6,"unit":"ratio"}})
        );
        // TypeSafe sends `confidence: null` beside a box it found.
        let unsure = answers_from_systemone(
            &json!({"answers":{"mug":{"type":"box","confidence":null,
                "box":{"top":0,"bottom":1,"left":0,"right":1}}}}),
            &dreq,
            false,
        )
        .unwrap();
        let resp = to_value(&to_decisions_response(
            "a",
            &dreq,
            &unsure,
            &DecisionUsage::default(),
        ));
        assert_eq!(
            resp["answers"][0],
            json!({"type":"box","name":"mug","confidence":null,
                   "box":{"top":0,"bottom":1,"left":0,"right":1}})
        );
        let none = answers_from_systemone(
            &json!({"answers":{"mug":{"type":"box","box":null}}}),
            &dreq,
            false,
        )
        .unwrap();
        let resp = to_value(&to_decisions_response(
            "a",
            &dreq,
            &none,
            &DecisionUsage::default(),
        ));
        assert_eq!(
            resp["answers"][0],
            json!({"type":"box","name":"mug","box":null,"confidence":null})
        );

        let sreq = parse_systemone_request(&parse(
            r#"{"state":"x","questions":{"mug":{"type":"box","instructions":{"find":"mug"}}}}"#,
        ))
        .unwrap();
        let out = to_value(&to_decisions_request("gpt", &sreq, 0, 0).unwrap());
        assert_eq!(
            out["questions"],
            json!([{"type":"box","name":"mug","instructions":"{\"find\":\"mug\"}"}])
        );
        let body = json!({"model":"gpt","usage":{"input_tokens":1,"output_tokens":1,"total_tokens":2},
            "answers":[{"type":"box","name":"mug","confidence":0.7,
                        "box":{"top":1,"bottom":2,"left":3,"right":4}}]});
        let answers = answers_from_decisions(&body, &sreq).unwrap();
        let resp = to_value(&to_systemone_response(
            "a",
            &sreq,
            &answers,
            &DecisionUsage::default(),
        ));
        assert_eq!(
            resp["answers"],
            json!({"mug":{"type":"box","box":{"top":1,"bottom":2,"left":3,"right":4},"confidence":0.7}})
        );
    }

    #[test]
    fn multipart_parts_are_inlined_into_the_assets_that_name_them() {
        let png = bytes::Bytes::from_static(b"\x89PNG\r\n\x1a\nrest");
        let doc = parse(
            r#"{"model":"m","state":"photo","assets":{
                "photo":{"type":"image","part":"file1","format":"jpg"},
                "raw":{"part":"file2","format":"jpg"},
                "inline":{"format":"png","data_base64":"iVBO"}},"questions":{}}"#,
        );
        let out = to_value(
            &inline_form_assets(
                doc.clone(),
                vec![
                    ("file1".into(), png.clone()),
                    ("file2".into(), bytes::Bytes::from_static(b"\x00\x01")),
                ],
            )
            .unwrap(),
        );
        assert_eq!(
            out["assets"],
            json!({
                "photo":{"type":"image","format":"png","data_base64":"iVBORw0KGgpyZXN0"},
                "raw":{"format":"jpg","data_base64":"AAE="},
                "inline":{"format":"png","data_base64":"iVBO"},
            })
        );
        for files in [
            vec![("file1".to_owned(), png.clone())],
            vec![
                ("file1".to_owned(), png.clone()),
                ("file2".to_owned(), png.clone()),
                ("file3".to_owned(), png.clone()),
            ],
            vec![
                ("file1".to_owned(), png.clone()),
                ("file1".to_owned(), png.clone()),
                ("file2".to_owned(), png.clone()),
            ],
        ] {
            assert!(inline_form_assets(doc.clone(), files).is_err());
        }
        let no_format = parse(r#"{"assets":{"a":{"part":"f"}}}"#);
        let err = inline_form_assets(
            no_format,
            vec![("f".into(), bytes::Bytes::from_static(b"?"))],
        )
        .unwrap_err();
        assert!(err.contains("format"), "{err}");
    }
}
