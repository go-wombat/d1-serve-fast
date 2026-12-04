// Normalize only the span selected by d1. Ambiguous values keep their source text.
use regex::Regex;
use serde_json::Value;
use std::sync::OnceLock;
use unicode_normalization_alignments::{char::is_combining_mark, UnicodeNormalization};

macro_rules! re {
    ($pat:expr) => {{
        static RE: OnceLock<Regex> = OnceLock::new();
        RE.get_or_init(|| Regex::new($pat).unwrap())
    }};
}

fn unique<T: PartialEq>(mut items: impl Iterator<Item = T>) -> Option<T> {
    let first = items.next()?;
    items.all(|v| v == first).then_some(first)
}

const CURRENCIES: [(&str, char); 4] = [
    (
        "$ £ ₹ USD GBP CAD AUD NZD INR Rs. Rs MXN CNY RMB 元 HKD SGD",
        '.',
    ),
    ("R$ BRL ₽ RUB zł PLN kr SEK NOK DKK ₺ TRY", ','),
    ("¥ ￥ 円 ₩ ₫ Rp. Rp IDR JPY KRW VND CLP", ' '),
    ("€ EUR CHF", '?'),
];

fn currencies(s: &str) -> impl Iterator<Item = (usize, usize, &'static str, char)> + '_ {
    let mut skip = 0;
    s.char_indices().filter_map(move |(i, _)| {
        if i < skip {
            return None;
        }
        let (name, mark) = CURRENCIES
            .iter()
            .flat_map(|&(words, m)| words.split_whitespace().map(move |w| (w, m)))
            .filter(|(w, _)| {
                s.get(i..i + w.len())
                    .is_some_and(|v| v.eq_ignore_ascii_case(w))
                    && (!w.starts_with(|c: char| c.is_ascii_alphabetic())
                        || (!s[..i].ends_with(|c: char| c.is_alphanumeric() || c == '_')
                            && !s[i + w.len()..].starts_with(|c: char| c.is_ascii_alphabetic())))
            })
            .max_by_key(|(w, _)| w.len())?;
        skip = i + name.len();
        Some((i, skip, name, mark))
    })
}
pub fn unit(s: &str) -> Option<&'static str> {
    if s.trim_end().ends_with('%') {
        return Some("%");
    }
    let mut it = currencies(s);
    let name = it.next()?.2;
    it.next().is_none().then_some(name)
}
fn decimal(written: &str, context: &str) -> Option<char> {
    let context = re!(r"<\?[^>]*\?>").replace_all(context, "");
    let marks = |s: &str| {
        currencies(s)
            .map(|x| x.3)
            .filter(|m| *m != '?')
            .collect::<Vec<_>>()
    };
    let own = marks(written);
    if !own.is_empty() {
        return unique(own.into_iter());
    }
    let mut evidence = vec![];
    for m in re!(r"[0-9.,]+").find_iter(&context) {
        let n = m.as_str();
        if let Some((a, b)) = n.rsplit_once(['.', ',']) {
            let sep = n.as_bytes()[a.len()] as char;
            if a.starts_with(|c: char| c.is_ascii_digit())
                && (1..=2).contains(&b.len())
                && !a.contains(sep)
            {
                evidence.push(sep)
            } else if n.matches(sep).count() >= 2 && grouped(n, sep) {
                evidence.push(if sep == ',' { '.' } else { ',' })
            }
        }
    }
    if !evidence.is_empty() {
        return unique(evidence.into_iter());
    }
    let doc = marks(&context);
    if !doc.is_empty() {
        return unique(doc.into_iter());
    }
    unique(re!(r#"(?i)\b(?:locale|language|lang)["']?\s*[=:]\s*["']?(en|fr|de|es|it|pt|nl|pl|ru|sv|ja|zh|ko)\b"#)
        .captures_iter(&context).map(|m|match m[1].to_ascii_lowercase().as_str(){"en"|"zh"|"ja"|"ko"=>'.',_=>','}))
}
fn grouped(s: &str, sep: char) -> bool {
    let mut parts = s.split(sep);
    (1..=3).contains(&parts.next().unwrap().len())
        && parts.all(|p| p.len() == 3 && p.bytes().all(|b| b.is_ascii_digit()))
}
fn digits(s: &str, written: &str, context: &str) -> Option<String> {
    if !re!(r"^[0-9][0-9., '’]*$").is_match(s) {
        return None;
    }
    let clean;
    let s = if s.contains([' ', '\'', '’']) {
        if !re!(r"^[0-9]{1,3}(?:[ '’][0-9]{3})+(?:[.,][0-9]+)?$").is_match(s) {
            return None;
        }
        clean = s.replace([' ', '\'', '’'], "");
        clean.as_str()
    } else {
        s
    };
    if re!(r"^[0-9]{1,2}(?:,[0-9]{2})+,[0-9]{3}(?:\.[0-9]+)?$").is_match(s)
        && re!(r"(?i)₹|\bINR\b|\bRs\b|lakh|crore").is_match(&format!("{written}\n{context}"))
    {
        return Some(s.replace(',', ""));
    }
    let Some(i) = s.rfind(['.', ',']) else {
        return Some(s.into());
    };
    let mark = s.as_bytes()[i] as char;
    let other = if mark == ',' { '.' } else { ',' };
    let (a, b) = (&s[..i], &s[i + 1..]);
    if a.is_empty() || b.is_empty() {
        return None;
    }
    if a.contains(other) {
        if a.contains(mark) || !grouped(a, other) {
            return None;
        }
        return Some(format!("{}.{b}", a.replace(other, "")));
    }
    let point = decimal(written, context);
    if a.contains(mark) || point.is_some_and(|p| p != mark) {
        return grouped(s, mark).then(|| s.replace(mark, ""));
    }
    if point.is_none() && a.len() <= 3 && b.len() == 3 {
        return None;
    }
    Some(format!("{a}.{b}"))
}
pub fn number(written: &str, context: &str, hint: Option<&str>) -> Option<Value> {
    let context = format!(
        "{context}\n{}",
        hint.filter(|s| currencies(s.trim()).any(|(a, b, _, _)| a == 0 && b == s.trim().len()))
            .unwrap_or("")
    );
    let clean = written
        .trim()
        .replace('−', "-")
        .replace(['\u{a0}', '\u{202f}'], " ");
    let mut s = clean.strip_suffix('%').unwrap_or(&clean).trim();
    let parens = s.starts_with('(') && s.ends_with(')');
    if parens {
        s = s[1..s.len() - 1].trim()
    }
    let (mut currency, mut sign) = (false, None);
    for _ in 0..2 {
        if !currency {
            if let Some((a, b, _, _)) = currencies(s).find(|&(a, b, _, _)| a == 0 || b == s.len()) {
                s = if a == 0 { &s[b..] } else { &s[..a] }.trim();
                currency = true;
            }
        }
        if sign.is_none() && s.starts_with(['+', '-']) {
            sign = Some(s.starts_with('-'));
            s = s[1..].trim()
        }
    }
    if parens && sign.is_some() {
        return None;
    }
    let mut power = 0;
    if let Some(m) = re!(r"(?i)([\p{L}]+)\.?$").captures(s) {
        power=match m[1].to_lowercase().as_str(){
            "thousand"|"mil"|"tausend"|"тыс"|"千"=>3,"万"|"萬"=>4,"lakh"|"lakhs"=>5,
            "million"|"millions"|"mio"|"mln"|"millón"|"millones"|"milhão"|"milhões"|"milione"|"milioni"|"млн"=>6,
            "crore"|"crores"=>7,"亿"|"億"=>8,
            "billion"|"billions"|"milliard"|"milliards"|"milliarde"|"milliarden"|"mrd"|"miliardo"|"miliardi"|"млрд" if &m[1]!="Billion"=>9,
            "trillion"=>12,
            suffix @ ("k"|"m"|"b"|"bn") if !s.ends_with('.') && s[..m.get(0)?.start()].ends_with(|c:char|c.is_ascii_digit()) &&
              (currency||currencies(&context).next().is_some()||re!(r"(?i)\b(money|price|invoice|revenue|cost|count|quantity|population|people|items|units|users|downloads)\b").is_match(&context)) =>
              match suffix{"k"=>3,"m"=>6,_=>9},
            _=>return None
        };
        s = s[..m.get(0)?.start()].trim_end()
    }
    let digits = digits(s, written, &context)?;
    let sign = if parens || sign == Some(true) {
        "-"
    } else {
        ""
    };
    // Keep integral amounts exact, including identifiers above the f64 integer limit.
    let (whole, fraction) = digits.split_once('.').unwrap_or((&digits, ""));
    let fraction = fraction.trim_end_matches('0');
    if fraction.len() <= power {
        let integer = format!(
            "{sign}{whole}{fraction}{}",
            "0".repeat(power - fraction.len())
        );
        return if sign.is_empty() {
            integer.parse::<u64>().ok().map(Value::from)
        } else {
            integer.parse::<i64>().ok().map(Value::from)
        };
    }
    let value = format!("{sign}{digits}e{power}").parse::<f64>().ok()?;
    value.is_finite().then(|| Value::from(value))
}

fn fold(s: &str) -> String {
    s.to_lowercase()
        .nfkd()
        .map(|(c, _)| c)
        .filter(|&c| !is_combining_mark(c))
        .collect()
}
fn month(s: &str) -> Option<u32> {
    const MONTHS: [&str; 12] = [
        "january janvier januar enero gennaio janeiro januari stycznia styczen января janv",
        "february fevrier februar febrero febbraio fevereiro februari lutego luty февраля fevr",
        "march mars marz marzo marco maart marca марта",
        "april avril abril aprile kwietnia kwiecien апреля",
        "may mai mayo maggio maio mei maj maja мая",
        "june juin juni junio giugno junho czerwca czerwiec июня",
        "july juillet juli julio luglio julho lipca lipiec июля juil",
        "august aout agosto augustus augusti sierpnia sierpien августа",
        "september septembre septiembre settembre setembro wrzesnia wrzesien сентября sept",
        "october octobre oktober octubre ottobre outubro pazdziernika pazdziernik октября",
        "november novembre noviembre novembro listopada listopad ноября",
        "december decembre dezember diciembre dicembre dezembro grudnia grudzien декабря",
    ];
    unique(MONTHS.iter().enumerate().filter_map(|(i, names)| {
        names
            .split_whitespace()
            .any(|n| n == s || s.chars().count() == 3 && n.starts_with(s))
            .then_some(i as u32 + 1)
    }))
}
fn iso(y: u32, m: u32, d: u32) -> Option<String> {
    let last = match m {
        2 if y % 4 == 0 && (y % 100 != 0 || y % 400 == 0) => 29,
        2 => 28,
        4 | 6 | 9 | 11 => 30,
        1..=12 => 31,
        _ => return None,
    };
    ((1..=9999).contains(&y) && (1..=last).contains(&d)).then(|| format!("{y:04}-{m:02}-{d:02}"))
}
fn numeric() -> &'static Regex {
    re!(r"\b([0-9]{1,4})([/.-])([0-9]{1,2})([/.-])([0-9]{2,4})\b")
}
fn day_first(context: &str) -> Option<bool> {
    let mut explicit = vec![];
    for m in re!(r"\b([a-z]+)\s*[/.-]\s*([a-z]+)\s*[/.-]\s*(?:yy|yyyy|aa|aaaa|jj|jjjj|year|annee|jahr|ano|anno)\b").captures_iter(context){
        let day=|w:&str|matches!(w,"d"|"dd"|"j"|"jj"|"t"|"tt"|"g"|"gg"|"day"|"jour"|"tag"|"dia"|"giorno");
        let mon=|w:&str|matches!(w,"m"|"mm"|"month"|"mois"|"monat"|"mes"|"mese");
        if day(&m[1])&&mon(&m[2]){explicit.push(true)}
        if mon(&m[1])&&day(&m[2]){explicit.push(false)}
    }
    if !explicit.is_empty() {
        return unique(explicit.into_iter());
    }
    let mut locales=re!(r#"\b(?:locale|language|lang|langue|sprache|idioma|lingua)["']?\s*[=:]\s*["']?(en(?:[-_](?:us|gb|au|ca))?|fr(?:[-_]fr)?|de(?:[-_]de)?|es(?:[-_]es)?|it(?:[-_]it)?)\b"#)
        .captures_iter(context).map(|c|!matches!(&c[1],"en"|"en-us"|"en_us")).peekable();
    if locales.peek().is_some() {
        return unique(locales);
    }
    unique(numeric().captures_iter(context).filter_map(|m| {
        if m[2] != m[4] || m[5].len() != 4 {
            return None;
        }
        let (a, b, y) = (m[1].parse().ok()?, m[3].parse().ok()?, m[5].parse().ok()?);
        if (a > 12) == (b > 12) {
            return None;
        }
        iso(y, std::cmp::min(a, b), std::cmp::max(a, b)).map(|_| a > 12)
    }))
}
fn ordered(y: u32, a: u32, b: u32, order: Option<bool>) -> Option<String> {
    unique(
        [true, false]
            .into_iter()
            .filter(|&d| order.is_none_or(|o| d == o))
            .filter_map(|d| if d { iso(y, b, a) } else { iso(y, a, b) }),
    )
}
fn named(s: &str) -> Option<String> {
    let s = re!(r"([0-9])(?:st|nd|rd|th|er|\.?[oa])\b").replace_all(s, "$1");
    let words: Vec<_> = s
        .split(|c: char| c.is_whitespace() || matches!(c, ',' | '.'))
        .filter(|w| !matches!(*w, "" | "de" | "of" | "the" | "le" | "el" | "il" | "den"))
        .collect();
    let words=if words.len()==4&&re!(r"^(mon(day)?|tue(s(day)?)?|wed(nesday)?|thu(r(s(day)?)?)?|fri(day)?|sat(urday)?|sun(day)?|lundi|mardi|mercredi|jeudi|vendredi|samedi|dimanche|montag|dienstag|mittwoch|donnerstag|freitag|samstag|sonntag|lunes|martes|miercoles|jueves|viernes|sabado|domingo|lunedi|martedi|mercoledi|giovedi|venerdi|sabato|domenica|segunda|terca|quarta|quinta|sexta)(-feira)?$").is_match(words[0]){&words[1..]}else{&words[..]};
    let [a, b, y] = words else { return None };
    if y.len() != 4 {
        return None;
    }
    let (m, d) = if let Some(m) = month(a) {
        (m, b)
    } else {
        (month(b)?, a)
    };
    iso(y.parse().ok()?, m, d.parse().ok()?)
}
fn calendar(s: &str, context: &str) -> Option<String> {
    if let Some(m) = numeric().captures(s).filter(|m| &m[0] == s) {
        if m[2] != m[4] {
            return None;
        }
        let (a, b, c) = (m[1].parse().ok()?, m[3].parse().ok()?, m[5].parse().ok()?);
        if m[1].len() == 4 {
            return iso(a, b, c);
        }
        let context = fold(context);
        let order = day_first(&context);
        let y = match m[5].len() {
            4 => c,
            2 => {
                let full = numeric().captures_iter(&context).filter_map(|n| {
                    if n[2] != n[4] {
                        return None;
                    }
                    let (a, b, c) = (n[1].parse().ok()?, n[3].parse().ok()?, n[5].parse().ok()?);
                    if n[1].len() == 4 {
                        iso(a, b, c)
                    } else if n[5].len() == 4 {
                        ordered(c, a, b, order)
                    } else {
                        None
                    }
                });
                let words=re!(r"\b(?:[0-9]{1,2}\w*[ .]+(?:de +)?\p{L}+|\p{L}+[ .]+[0-9]{1,2}\w*)[ ,.]+(?:de +)?[0-9]{4}\b")
                    .find_iter(&context).filter_map(|m|named(m.as_str()));
                unique(full.chain(words).filter_map(|s| s[..2].parse::<u32>().ok()))? * 100 + c
            }
            _ => return None,
        };
        return ordered(y, a, b, order);
    }
    if let Some(m) =
        re!(r"^([0-9]{4})\s*[年년]\s*([0-9]{1,2})\s*[月월]\s*([0-9]{1,2})\s*[日일]$").captures(s)
    {
        return iso(m[1].parse().ok()?, m[2].parse().ok()?, m[3].parse().ok()?);
    }
    named(&fold(s))
}
pub fn date(s: &str, context: &str) -> Option<String> {
    let s = s.trim();
    let Some(t)=re!(r"^(.+?)[T\s]+([0-9]{1,2}):([0-5][0-9])(?::([0-5][0-9])(?:\.([0-9]+))?)?(Z|[+-](?:[01][0-9]|2[0-3]):[0-5][0-9])?$").captures(s) else{return calendar(s,context)};
    let h: u32 = t[2].parse().ok()?;
    if h > 23 {
        return None;
    }
    let day = calendar(&t[1], context)?;
    let sec = t.get(4).map_or("00", |m| m.as_str());
    let mut frac = t
        .get(5)
        .map_or("", |m| m.as_str())
        .chars()
        .take(6)
        .collect::<String>();
    if frac.contains(|c| c != '0') {
        frac = format!(".{frac:0<6}")
    } else {
        frac.clear()
    }
    let tz = match t.get(6).map(|m| m.as_str()) {
        None => "",
        Some("Z" | "-00:00") => "+00:00",
        Some(v) => v,
    };
    Some(format!("{day}T{h:02}:{}:{sec}{frac}{tz}", &t[3]))
}

// Walk the same ordered tree serde rendered. Skip object keys, retain the byte
// bounds inside each quoted value and its RFC 6901 pointer.
pub fn paths(value: &Value, rendered: &str) -> Vec<(usize, usize, String)> {
    fn visit<'a>(
        v: &Value,
        path: &str,
        strings: &mut impl Iterator<Item = regex::Match<'a>>,
        out: &mut Vec<(usize, usize, String)>,
    ) {
        match v {
            Value::Object(map) => {
                for (key, child) in map {
                    strings.next();
                    let key = key.replace('~', "~0").replace('/', "~1");
                    visit(child, &format!("{path}/{key}"), strings, out)
                }
            }
            Value::Array(items) => {
                for (i, child) in items.iter().enumerate() {
                    visit(child, &format!("{path}/{i}"), strings, out)
                }
            }
            Value::String(_) => {
                if let Some(m) = strings.next() {
                    out.push((m.start() + 1, m.end() - 1, path.into()))
                }
            }
            _ => (),
        }
    }
    let mut out = vec![];
    let mut strings = re!(r#""(?:[^"\\]|\\.)*""#).find_iter(rendered);
    visit(value, "", &mut strings, &mut out);
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn written_values() {
        assert_eq!(date("03/04/2026", ""), None);
        assert_eq!(
            date("03/04/2026", "DD/MM/YYYY").as_deref(),
            Some("2026-04-03")
        );
        assert_eq!(date("29 février 2025", ""), None);
        assert_eq!(
            date("29 февраля 2024 9:15Z", "").as_deref(),
            Some("2024-02-29T09:15:00+00:00")
        );
        assert_eq!(number("1,250", "", None), None);
        assert_eq!(number("($1,250.50)", "", None), Some(Value::from(-1250.5)));
        assert_eq!(number("1 250,50 €", "", None), Some(Value::from(1250.5)));
        assert_eq!(number("3.4M", "revenue", None), Some(Value::from(3400000)));
    }
}
