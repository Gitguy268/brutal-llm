//! OpenAI-compatible HTTP server on `std::net`.
//!
//! The thread that owns the model writes one token for every running request in turn, as many
//! requests as the engine has slots; the others wait in a short queue. It listens on 127.0.0.1 only and refuses requests made by foreign web pages.
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{Ipv4Addr, TcpListener, TcpStream};
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::mpsc::{Receiver, RecvTimeoutError, Sender, SyncSender, TrySendError, channel, sync_channel};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use crate::engine::Engine;
use crate::json::{Json, quote};
use crate::kvfile::{MIN_TOKENS, Store};
use crate::profiler::RunStats;
use crate::sampler::{Sampler, SamplerConfig};
use crate::spec::{Speculator, chunk_len, prefill_draft, round};
use crate::tokenizer::{Message, Tokenizer};

const MAX_BODY: usize = 8 << 20;
const MAX_HEAD: u64 = 32 << 10;
const MAX_CONNECTIONS: usize = 64;
const QUEUE: usize = 16;
/// Prompt tokens read between two tokens of the other answers.
const BUSY_CHUNK: usize = 128;

pub struct Settings {
    pub port: u16,
    pub model_name: String,
    /// Used where a request does not say otherwise.
    pub sampling: SamplerConfig,
    pub think: Option<bool>,
    /// Conversations kept on disk.
    pub store: Option<Store>,
}

/// An HTTP status and a message for the client.
type Refusal = (u16, String);

enum Prompt {
    Chat(Vec<Message>, Option<bool>),
    Text(String),
}

struct Job {
    prompt: Prompt,
    /// `None` = until the context is full.
    max_tokens: Option<usize>,
    sampling: SamplerConfig,
    stop: Vec<String>,
    reply: Sender<Event>,
}

enum Event {
    Refused(Refusal),
    Text(String),
    Done { stopped: bool, prompt: usize, cached: usize, output: usize },
}

/// A conversation in the engine's memory.
#[derive(Default)]
struct Slot {
    /// What was read and written; the engine's cache holds the first `pos()` of it.
    history: Vec<u32>,
    /// Turn in which it was last given to a request.
    used: u64,
    busy: bool,
}

/// A request that has a slot.
struct Running {
    slot: usize,
    tokens: Vec<u32>,
    /// Prompt tokens in the cache, and how many of them were there before.
    read: usize,
    cached: usize,
    made: Vec<u32>,
    max: usize,
    sampler: Sampler,
    out: Output,
    reply: Sender<Event>,
    stopped: bool,
    done: bool,
    /// Positions the draft model is ahead.
    draft_offset: usize,
}

struct Server {
    model: Box<dyn Engine>,
    draft: Option<Box<dyn Engine>>,
    spec: Speculator,
    slots: Vec<Slot>,
    running: Vec<Running>,
    store: Option<Store>,
    turn: u64,
}

pub fn run(mut set: Settings, model: Box<dyn Engine>, draft: Option<Box<dyn Engine>>, spec: Speculator) -> Result<(), String> {
    let listener = TcpListener::bind((Ipv4Addr::LOCALHOST, set.port)).map_err(|e| format!("cannot listen on port {}: {e}", set.port))?;
    let addr = listener.local_addr().map_err(|e| e.to_string())?;
    let (queue, jobs) = sync_channel::<Job>(QUEUE);
    // A draft model follows one conversation.
    let slots = if draft.is_some() { 1 } else { model.slots() };
    eprintln!("[serve] {} on http://{addr}/v1, {slots} at a time", set.model_name);
    let store = set.store.take();
    let set = Arc::new(set);
    std::thread::spawn(move || accept(listener, set, queue));
    let slots = (0..slots).map(|_| Slot::default()).collect();
    Server { model, draft, spec, slots, running: Vec::new(), store, turn: 0 }.serve(jobs)
}

impl Server {
    fn serve(mut self, jobs: Receiver<Job>) -> Result<(), String> {
        loop {
            while self.running.len() < self.slots.len() {
                let job = if self.running.is_empty() {
                    match jobs.recv() {
                        Ok(job) => job,
                        Err(_) => return Ok(()),
                    }
                } else {
                    match jobs.try_recv() {
                        Ok(job) => job,
                        Err(_) => break,
                    }
                };
                let reply = job.reply.clone();
                if let Err(e) = self.admit(job) {
                    let _ = reply.send(Event::Refused(e));
                }
            }
            if let Err(e) = self.step() {
                eprintln!("[serve] {e}");
                // The caches may be half-written after an error.
                for r in self.running.drain(..) {
                    let _ = r.reply.send(Event::Refused((500, e.clone())));
                }
                for (i, s) in self.slots.iter_mut().enumerate() {
                    *s = Slot::default();
                    self.model.use_slot(i);
                    self.model.reset_cache()?;
                }
                if let Some(d) = self.draft.as_mut() {
                    d.reset_cache()?;
                }
            }
        }
    }

    /// Gives the request a slot, keeping what its prompt shares with an earlier conversation.
    fn admit(&mut self, job: Job) -> Result<(), Refusal> {
        let model = &mut *self.model;
        let tokens = match &job.prompt {
            Prompt::Chat(messages, think) => model.tokenizer().encode_chat(messages, *think).map_err(|e| (400, e))?,
            Prompt::Text(t) => model.tokenizer().encode(t, None),
        };
        if tokens.is_empty() {
            return Err((400, "the prompt is empty".into()));
        }
        // One place for the token that is being generated.
        let room = model.max_seq().saturating_sub(tokens.len() + 1);
        if room == 0 {
            return Err((400, format!("the prompt has {} tokens and the context holds {} (raise --ctx)", tokens.len(), model.max_seq())));
        }

        let mut best = None;
        for (i, s) in self.slots.iter().enumerate().filter(|(_, s)| !s.busy) {
            model.use_slot(i);
            let shared = tokens.iter().zip(&s.history[..s.history.len().min(model.pos())]).take_while(|(a, b)| a == b).count();
            // A few shared words at the start are no reason to overwrite a recent conversation.
            let key = (if shared * 2 >= s.history.len().min(tokens.len()) { shared } else { 0 }, std::cmp::Reverse(s.used));
            if best.is_none_or(|(k, _, _)| key > k) {
                best = Some((key, i, shared));
            }
        }
        let (_, slot, mut keep) = best.expect("a slot is free");
        model.use_slot(slot);
        keep = keep.min(tokens.len() - 1);
        if !model.can_rewind() && keep < model.pos() {
            keep = 0;
        }
        if self.draft.is_none()
            && let Some((kv, n, found)) = self.store.as_mut().and_then(|s| s.find(&tokens[..tokens.len() - 1], keep, |n| model.kv_bytes(n)))
        {
            model.load_kv(&kv, n, found);
            keep = found;
        }
        if model.rather_restart(keep, tokens.len()) {
            keep = 0;
        }
        if let Some(d) = self.draft.as_mut() {
            // A draft model with an extra thinking block in its prompt sits at other positions.
            let aligned = d.can_rewind() && d.tokenizer().has_think_template == model.tokenizer().has_think_template;
            keep = if aligned { keep.min(d.pos()) } else { 0 };
            d.rollback_kv(keep);
        }
        let ready = if keep == 0 {
            // Also clears recurrent state, which a rollback does not.
            model.reset_cache().and_then(|_| self.draft.as_mut().map_or(Ok(()), |d| d.reset_cache()))
        } else {
            model.rollback_kv(keep);
            Ok(())
        };
        ready.map_err(|e| (500, e))?;

        self.turn += 1;
        self.slots[slot] = Slot { history: tokens.clone(), used: self.turn, busy: true };
        if self.running.is_empty() {
            self.spec.begin_request();
        }
        self.running.push(Running {
            slot,
            tokens,
            read: keep,
            cached: keep,
            made: Vec::new(),
            max: job.max_tokens.unwrap_or(room).min(room),
            sampler: Sampler::new(job.sampling),
            out: Output { text: String::new(), sent: 0, pending: Vec::new(), stop: job.stop },
            reply: job.reply,
            stopped: false,
            done: false,
            draft_offset: 0,
        });
        Ok(())
    }

    /// Reads a piece of one waiting prompt, then writes a token for everyone past that point.
    fn step(&mut self) -> Result<(), String> {
        let mut stats = RunStats::default();
        let model = &mut *self.model;
        let writing = self.running.iter().filter(|r| r.read == r.tokens.len()).count();
        if let Some(r) = self.running.iter_mut().find(|r| r.read < r.tokens.len()) {
            model.use_slot(r.slot);
            let most = if writing > 0 { model.max_batch().min(BUSY_CHUNK) } else { model.max_batch() };
            let end = r.read + chunk_len(r.tokens.len() - r.read, most);
            let last = end == r.tokens.len();
            let greedy = r.sampler.greedy();
            let (best, _) = model.forward_tokens(&r.tokens[r.read..end], false, greedy && last, &mut stats)?;
            r.read = end;
            if last {
                if let Some(d) = self.draft.as_mut() {
                    r.draft_offset = prefill_draft(&mut **d, model.tokenizer(), &r.tokens[r.cached..])?;
                }
                let history = &mut self.slots[r.slot].history;
                let tok = match best {
                    Some(t) if greedy => t,
                    _ => r.sampler.sample(model.logits_row_mut(0), history),
                };
                history.push(tok);
                r.made.push(tok);
                r.done = !r.emit(tok, model.tokenizer()) || r.made.len() >= r.max;
            } else if r.reply.send(Event::Text(String::new())).is_err() {
                // The client left while its prompt was being read.
                r.done = true;
            }
        }

        let mut group: Vec<&mut Running> = self.running.iter_mut().filter(|r| r.read == r.tokens.len() && !r.done).collect();
        if let [r] = &mut group[..] {
            // Drafting only pays for one answer at a time: with more, their tokens fill the batch.
            model.use_slot(r.slot);
            let Running { made, max, sampler, out, reply, stopped, draft_offset, slot, .. } = &mut **r;
            let history = &mut self.slots[*slot].history;
            let draft = self.draft.as_mut().map(|d| &mut **d as &mut dyn Engine);
            let mut each = |t, tok: &Tokenizer| emit(out, reply, stopped, t, tok);
            let go = round(model, draft, *draft_offset, history, made, *max, sampler, &mut self.spec, &mut stats, &mut each)?;
            r.done = !go || r.made.len() >= r.max;
        } else if !group.is_empty() {
            let next: Vec<(usize, u32)> = group.iter().map(|r| (r.slot, *r.made.last().unwrap())).collect();
            model.forward_slots(&next, &mut stats)?;
            for (i, r) in group.iter_mut().enumerate() {
                let history = &mut self.slots[r.slot].history;
                let tok = if r.sampler.greedy() { model.argmax_row(i) } else { r.sampler.sample(model.logits_row_mut(i), history) };
                history.push(tok);
                r.made.push(tok);
                model.use_slot(r.slot);
                r.done = !r.emit(tok, model.tokenizer()) || r.made.len() >= r.max || model.pos() + 2 >= model.max_seq();
            }
        }

        let mut i = 0;
        while i < self.running.len() {
            if self.running[i].done {
                let r = self.running.swap_remove(i);
                self.finish(r);
            } else {
                i += 1;
            }
        }
        Ok(())
    }

    fn finish(&mut self, mut r: Running) {
        if !r.stopped {
            let tail = r.out.rest() + &String::from_utf8_lossy(&r.out.pending);
            if !tail.is_empty() {
                let _ = r.reply.send(Event::Text(tail));
            }
        }
        let _ = r.reply.send(Event::Done { stopped: r.stopped, prompt: r.tokens.len(), cached: r.cached, output: r.made.len() });
        let slot = &mut self.slots[r.slot];
        slot.busy = false;
        self.model.use_slot(r.slot);
        let n = slot.history.len().min(self.model.pos());
        slot.history.truncate(n);
        // Not for a few new words: saving copies the whole conversation.
        if let Some(store) = &mut self.store
            && n >= MIN_TOKENS
            && n - r.cached >= MIN_TOKENS / 4
            && let Some(kv) = self.model.save_kv(n)
        {
            store.save(&slot.history, kv);
        }
    }
}

impl Running {
    fn emit(&mut self, t: u32, tok: &Tokenizer) -> bool {
        emit(&mut self.out, &self.reply, &mut self.stopped, t, tok)
    }
}

/// Sends a token's text. False when the answer ends here, or when the client has gone.
fn emit(out: &mut Output, reply: &Sender<Event>, stopped: &mut bool, t: u32, tok: &Tokenizer) -> bool {
    if tok.is_stop(t) {
        *stopped = true;
        return false;
    }
    let (text, hit) = out.push(&tok.decode_token_bytes(t));
    *stopped = hit;
    (text.is_empty() || reply.send(Event::Text(text)).is_ok()) && !hit
}

/// Text produced so far, cut at the first stop string.
struct Output {
    text: String,
    sent: usize,
    pending: Vec<u8>,
    stop: Vec<String>,
}

impl Output {
    /// Adds a token's bytes; returns the text that is safe to send and whether a stop string was hit.
    fn push(&mut self, bytes: &[u8]) -> (String, bool) {
        self.pending.extend_from_slice(bytes);
        let valid = match std::str::from_utf8(&self.pending) {
            Ok(_) => self.pending.len(),
            // An unfinished character waits for its next bytes; invalid ones are replaced.
            Err(e) if e.error_len().is_none() => e.valid_up_to(),
            Err(_) => self.pending.len(),
        };
        let fresh: Vec<u8> = self.pending.drain(..valid).collect();
        self.text.push_str(&String::from_utf8_lossy(&fresh));
        let hit = self.stop.iter().filter_map(|s| self.text[self.sent..].find(s.as_str())).min();
        if let Some(at) = hit {
            self.text.truncate(self.sent + at);
            return (self.rest(), true);
        }
        // Hold back a tail that could be the start of a stop string.
        let tail = &self.text[self.sent..];
        let hold = self
            .stop
            .iter()
            .flat_map(|s| (1..s.len()).rev().find(|&n| s.is_char_boundary(n) && tail.ends_with(&s[..n])))
            .max()
            .unwrap_or(0);
        let end = self.text.len() - hold;
        let out = self.text[self.sent..end].to_string();
        self.sent = end;
        (out, false)
    }

    fn rest(&mut self) -> String {
        let out = self.text[self.sent..].to_string();
        self.sent = self.text.len();
        out
    }
}

fn accept(listener: TcpListener, set: Arc<Settings>, queue: SyncSender<Job>) {
    let open = Arc::new(AtomicUsize::new(0));
    for stream in listener.incoming() {
        let Ok(mut stream) = stream else { continue };
        if open.fetch_add(1, Ordering::SeqCst) >= MAX_CONNECTIONS {
            let _ = refuse(&mut stream, &(503, "too many connections".into()), "");
            open.fetch_sub(1, Ordering::SeqCst);
            continue;
        }
        let (set, queue, open) = (set.clone(), queue.clone(), open.clone());
        std::thread::spawn(move || {
            // An I/O error here only means the client went away.
            let _ = connection(stream, &set, &queue);
            open.fetch_sub(1, Ordering::SeqCst);
        });
    }
}

struct Request {
    method: String,
    path: String,
    origin: Option<String>,
    body: Vec<u8>,
}

fn is_local(host: &str) -> bool {
    let name = match host.strip_prefix('[') {
        Some(v6) => v6.split(']').next().unwrap_or(""),
        None => host.split(':').next().unwrap_or(""),
    };
    matches!(name, "localhost" | "127.0.0.1" | "::1")
}

fn read_request(stream: &TcpStream) -> std::io::Result<Result<Request, Refusal>> {
    let mut r = BufReader::new(stream.take(MAX_HEAD));
    let mut line = String::new();
    r.read_line(&mut line)?;
    let mut first = line.split_whitespace();
    let (method, path) = (first.next().unwrap_or("").to_string(), first.next().unwrap_or("").to_string());
    let (mut len, mut host, mut origin, mut wait) = (0usize, None, None, false);
    loop {
        let mut line = String::new();
        if r.read_line(&mut line)? == 0 {
            return Ok(Err((431, "the request headers are incomplete or too large".into())));
        }
        let line = line.trim_end();
        if line.is_empty() {
            break;
        }
        let Some((k, v)) = line.split_once(':') else { return Ok(Err((400, "malformed header".into()))) };
        let v = v.trim();
        match k.to_ascii_lowercase().as_str() {
            "content-length" => match v.parse() {
                Ok(n) => len = n,
                Err(_) => return Ok(Err((400, "bad Content-Length".into()))),
            },
            "transfer-encoding" => return Ok(Err((411, "send a Content-Length instead of chunks".into()))),
            "host" => host = Some(v.to_string()),
            "origin" => origin = Some(v.to_string()),
            "expect" => wait = true,
            _ => {}
        }
    }
    // A web page elsewhere can reach localhost through the browser: check who is asking (Origin)
    // and under which name (Host, against DNS rebinding).
    if host.as_deref().is_some_and(|h| !is_local(h)) {
        return Ok(Err((403, "this server only answers to localhost".into())));
    }
    if origin.as_deref().is_some_and(|o| !o.split_once("://").is_some_and(|(_, h)| is_local(h))) {
        return Ok(Err((403, "requests from other websites are not allowed".into())));
    }
    if len > MAX_BODY {
        return Ok(Err((413, format!("the body is larger than {} MiB", MAX_BODY >> 20))));
    }
    if wait {
        (&mut &*stream).write_all(b"HTTP/1.1 100 Continue\r\n\r\n")?;
    }
    r.get_mut().set_limit(len as u64);
    let mut body = Vec::new();
    r.take(len as u64).read_to_end(&mut body)?;
    if body.len() < len {
        return Ok(Err((400, "the body is shorter than Content-Length".into())));
    }
    Ok(Ok(Request { method, path, origin, body }))
}

fn head(status: u16, kind: &str, cors: &str) -> String {
    let reason = match status {
        200 => "OK",
        204 => "No Content",
        400 => "Bad Request",
        403 => "Forbidden",
        404 => "Not Found",
        405 => "Method Not Allowed",
        411 => "Length Required",
        413 => "Content Too Large",
        431 => "Request Header Fields Too Large",
        503 => "Service Unavailable",
        _ => "Internal Server Error",
    };
    format!("HTTP/1.1 {status} {reason}\r\nContent-Type: {kind}\r\nConnection: close\r\n{cors}")
}

fn send(s: &mut TcpStream, status: u16, cors: &str, body: &str) -> std::io::Result<()> {
    s.write_all(format!("{}Content-Length: {}\r\n\r\n{body}", head(status, "application/json", cors), body.len()).as_bytes())
}

fn error_json(status: u16, message: &str) -> String {
    let kind = if status >= 500 { "server_error" } else { "invalid_request_error" };
    format!(r#"{{"error":{{"message":{},"type":"{kind}","param":null,"code":null}}}}"#, quote(message))
}

fn refuse(s: &mut TcpStream, e: &Refusal, cors: &str) -> std::io::Result<()> {
    send(s, e.0, cors, &error_json(e.0, &e.1))?;
    // Closing with unread input resets the connection, and the client may miss the answer.
    s.shutdown(std::net::Shutdown::Write)?;
    std::io::copy(&mut (&*s).take(2 * MAX_BODY as u64), &mut std::io::sink()).map(|_| ())
}

fn connection(mut s: TcpStream, set: &Settings, queue: &SyncSender<Job>) -> std::io::Result<()> {
    s.set_read_timeout(Some(Duration::from_secs(10)))?;
    s.set_write_timeout(Some(Duration::from_secs(30)))?;
    s.set_nodelay(true)?;
    let req = match read_request(&s)? {
        Ok(r) => r,
        Err(e) => return refuse(&mut s, &e, ""),
    };
    let cors = match &req.origin {
        // Echoed only after `is_local` accepted it.
        Some(o) => format!("Access-Control-Allow-Origin: {o}\r\nAccess-Control-Allow-Headers: authorization, content-type\r\nVary: Origin\r\n"),
        None => String::new(),
    };
    let path = req.path.split('?').next().unwrap_or("");
    let chat = path == "/v1/chat/completions";
    match (req.method.as_str(), path) {
        ("OPTIONS", _) => s.write_all((head(204, "text/plain", &cors) + "\r\n").as_bytes()),
        ("GET", "/health") => send(&mut s, 200, &cors, r#"{"status":"ok"}"#),
        ("GET", "/v1/models") => {
            let id = quote(&set.model_name);
            send(&mut s, 200, &cors, &format!(r#"{{"object":"list","data":[{{"id":{id},"object":"model","created":0,"owned_by":"local"}}]}}"#))
        }
        ("POST", "/v1/chat/completions" | "/v1/completions") => {
            let (reply, events) = channel();
            let parsed = std::str::from_utf8(&req.body)
                .map_err(|_| "the body is not UTF-8".to_string())
                .and_then(Json::parse)
                .and_then(|j| read_job(&j, chat, set, reply));
            let (job, options) = match parsed {
                Ok(j) => j,
                Err(e) => return refuse(&mut s, &(400, e), &cors),
            };
            match queue.try_send(job) {
                Ok(()) => respond(&mut s, &events, chat, options, set, &cors),
                Err(TrySendError::Full(_)) => refuse(&mut s, &(503, "too many requests are waiting".into()), &cors),
                Err(TrySendError::Disconnected(_)) => refuse(&mut s, &(500, "the model has stopped".into()), &cors),
            }
        }
        (_, "/health" | "/v1/models" | "/v1/chat/completions" | "/v1/completions") => {
            refuse(&mut s, &(405, format!("{} is not allowed here", req.method)), &cors)
        }
        _ => refuse(&mut s, &(404, format!("no such endpoint: {path}")), &cors),
    }
}

struct Stream {
    on: bool,
    usage: bool,
}

fn read_job(j: &Json, chat: bool, set: &Settings, reply: Sender<Event>) -> Result<(Job, Stream), String> {
    if !matches!(j, Json::Obj(_)) {
        return Err("the body must be a JSON object".into());
    }
    let number = |key: &str, low: f64, high: f64| match j.get(key) {
        None => Ok(None),
        Some(v) => match v.num() {
            Some(n) if (low..=high).contains(&n) => Ok(Some(n)),
            _ => Err(format!("{key} must be a number from {low} to {high}")),
        },
    };
    let flag = |key: &str| match j.get(key) {
        None => Ok(false),
        Some(v) => v.bool().ok_or(format!("{key} must be true or false")),
    };
    // Refused rather than ignored: the answer would not be what was asked for.
    if matches!(j.get("tools").or(j.get("functions")), Some(Json::Arr(t)) if !t.is_empty()) {
        return Err("tools are not supported".into());
    }
    if j.get("response_format").and_then(|f| f.get("type")).and_then(Json::str).is_some_and(|t| t != "text") {
        return Err("response_format is not supported".into());
    }
    if number("n", 1.0, 128.0)?.is_some_and(|n| n != 1.0) {
        return Err("only n=1 is supported".into());
    }
    let prompt = if chat {
        let Some(Json::Arr(list)) = j.get("messages") else { return Err("messages must be a list".into()) };
        let think = j.get("chat_template_kwargs").and_then(|k| k.get("enable_thinking")).and_then(Json::bool);
        Prompt::Chat(list.iter().map(read_message).collect::<Result<_, _>>()?, think.or(set.think))
    } else {
        Prompt::Text(j.get("prompt").and_then(Json::str).ok_or("prompt must be a string")?.to_string())
    };
    let stop = match j.get("stop") {
        None => Vec::new(),
        Some(Json::Str(s)) => vec![s.clone()],
        Some(Json::Arr(a)) => a.iter().map(|s| s.str().map(String::from).ok_or("stop must hold strings")).collect::<Result<_, _>>()?,
        Some(_) => return Err("stop must be a string or a list of strings".into()),
    };
    let most = |key| number(key, 1.0, 1e9).map(|n| n.map(|n| n as usize));
    let d = &set.sampling;
    let clock = SystemTime::now().duration_since(UNIX_EPOCH).map_or(1, |t| t.as_nanos() as u64);
    let job = Job {
        prompt,
        max_tokens: most("max_completion_tokens")?.or(most("max_tokens")?),
        sampling: SamplerConfig {
            temperature: number("temperature", 0.0, 2.0)?.map_or(d.temperature, |v| v as f32),
            top_p: number("top_p", 0.0, 1.0)?.map_or(d.top_p, |v| v as f32),
            top_k: number("top_k", 0.0, 1e6)?.map_or(d.top_k, |v| v as usize),
            repeat_penalty: number("repeat_penalty", 0.1, 10.0)?.map_or(d.repeat_penalty, |v| v as f32),
            repeat_last_n: d.repeat_last_n,
            seed: number("seed", 0.0, 9e15)?.map_or(clock, |v| v as u64),
        },
        stop: stop.into_iter().filter(|s| !s.is_empty()).collect(),
        reply,
    };
    let usage = j.get("stream_options").and_then(|o| o.get("include_usage")).and_then(Json::bool).unwrap_or(false);
    Ok((job, Stream { on: flag("stream")?, usage }))
}

fn read_message(m: &Json) -> Result<Message, String> {
    let role = match m.get("role").and_then(Json::str) {
        Some("developer") => "system",
        Some(r @ ("system" | "user" | "assistant")) => r,
        _ => return Err("every message needs the role system, user or assistant".into()),
    };
    let content = match m.get("content") {
        Some(Json::Str(s)) => s.clone(),
        Some(Json::Arr(parts)) => {
            let text = |p: &Json| (p.get("type")?.str()? == "text").then(|| p.get("text")?.str().map(String::from))?;
            parts.iter().map(|p| text(p).ok_or("only text content is supported")).collect::<Result<String, _>>()?
        }
        _ => return Err("every message needs text content".into()),
    };
    Ok(Message { role: role.into(), content })
}

/// The next event, or `None` once the client has closed the connection.
fn next(s: &TcpStream, events: &Receiver<Event>, checked: &mut Instant) -> std::io::Result<Option<Event>> {
    const EVERY: Duration = Duration::from_millis(250);
    loop {
        // By the clock, not only when idle: a non-streaming reply writes nothing until the end.
        if checked.elapsed() >= EVERY {
            *checked = Instant::now();
            s.set_read_timeout(Some(Duration::from_millis(1)))?;
            if matches!(s.peek(&mut [0]), Ok(0)) {
                return Ok(None);
            }
        }
        match events.recv_timeout(EVERY) {
            Ok(e) => return Ok(Some(e)),
            Err(RecvTimeoutError::Disconnected) => return Ok(Some(Event::Refused((500, "the model has stopped".into())))),
            Err(RecvTimeoutError::Timeout) => {}
        }
    }
}

fn respond(s: &mut TcpStream, events: &Receiver<Event>, chat: bool, stream: Stream, set: &Settings, cors: &str) -> std::io::Result<()> {
    static COUNT: AtomicUsize = AtomicUsize::new(1);
    let created = SystemTime::now().duration_since(UNIX_EPOCH).map_or(0, |t| t.as_secs());
    let kind = match (chat, stream.on) {
        (true, true) => "chat.completion.chunk",
        (true, false) => "chat.completion",
        _ => "text_completion",
    };
    let prefix = if chat { "chatcmpl" } else { "cmpl" };
    let id = format!("{prefix}-{created}-{}", COUNT.fetch_add(1, Ordering::Relaxed));
    let start = format!(r#"{{"id":"{id}","object":"{kind}","created":{created},"model":{}"#, quote(&set.model_name));
    // `part` is what the choice carries: a message, a delta or plain text.
    let choice = |part: String, finish: &str| format!(r#"{start},"choices":[{{"index":0,{part},"logprobs":null,"finish_reason":{finish}}}]"#);
    let delta = |text: &str, role: bool| match chat {
        true if role => format!(r#""delta":{{"role":"assistant","content":{}}}"#, quote(text)),
        true => format!(r#""delta":{{"content":{}}}"#, quote(text)),
        false => format!(r#""text":{}"#, quote(text)),
    };
    let mut text = String::new();
    let mut begun = false;
    let mut checked = Instant::now();
    loop {
        // Returning drops `events`, which makes the model stop at its next token.
        let Some(event) = next(s, events, &mut checked)? else { return Ok(()) };
        // Only sent to find out whether the client is still there.
        if matches!(&event, Event::Text(t) if t.is_empty()) {
            continue;
        }
        if stream.on && !begun && !matches!(event, Event::Refused(_)) {
            s.write_all((head(200, "text/event-stream", cors) + "Cache-Control: no-cache\r\n\r\n").as_bytes())?;
            if chat {
                s.write_all(format!("data: {}}}\n\n", choice(delta("", true), "null")).as_bytes())?;
            }
            begun = true;
        }
        match event {
            Event::Refused(e) if begun => {
                return s.write_all(format!("data: {}\n\n", error_json(e.0, &e.1)).as_bytes());
            }
            Event::Refused(e) => return refuse(s, &e, cors),
            Event::Text(t) if stream.on => s.write_all(format!("data: {}}}\n\n", choice(delta(&t, false), "null")).as_bytes())?,
            Event::Text(t) => text.push_str(&t),
            Event::Done { stopped, prompt, cached, output } => {
                let finish = if stopped { r#""stop""# } else { r#""length""# };
                let usage = format!(
                    r#""usage":{{"prompt_tokens":{prompt},"completion_tokens":{output},"total_tokens":{},"prompt_tokens_details":{{"cached_tokens":{cached}}}}}"#,
                    prompt + output
                );
                if !stream.on {
                    let part = match chat {
                        true => format!(r#""message":{{"role":"assistant","content":{}}}"#, quote(&text)),
                        false => format!(r#""text":{}"#, quote(&text)),
                    };
                    return send(s, 200, cors, &format!("{},{usage}}}", choice(part, finish)));
                }
                let part = if chat { r#""delta":{}"#.to_string() } else { r#""text":"""#.to_string() };
                let mut end = format!("data: {}}}\n\n", choice(part, finish));
                if stream.usage {
                    end += &format!("data: {start},\"choices\":[],{usage}}}\n\n");
                }
                return s.write_all((end + "data: [DONE]\n\n").as_bytes());
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn output_holds_back_stop_strings_and_split_characters() {
        let mut o = Output { text: String::new(), sent: 0, pending: Vec::new(), stop: vec!["END".into(), "\n\n".into()] };
        assert_eq!(o.push(b"one E"), ("one ".into(), false));
        assert_eq!(o.push(b"N"), (String::new(), false));
        assert_eq!(o.push(b"T\n"), ("ENT".into(), false));
        // The newline may be the start of a stop string, so it waits for the next character.
        assert_eq!(o.push(&[0xE2, 0x82]), (String::new(), false));
        assert_eq!(o.push(&[0xAC]), ("\n€".into(), false));
        assert_eq!(o.push(b"x END y"), ("x ".into(), true));
    }

    #[test]
    fn only_local_names_are_accepted() {
        for ok in ["localhost", "localhost:8080", "127.0.0.1:1", "[::1]:8080"] {
            assert!(is_local(ok), "{ok}");
        }
        for bad in ["evil.example", "localhost.evil.example", "127.0.0.1.evil.example:80", "[::2]", ""] {
            assert!(!is_local(bad), "{bad}");
        }
    }
}
