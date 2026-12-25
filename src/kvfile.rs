//! Prompts kept on disk: the tokens of a conversation with their keys and values, so that a
//! restarted server does not read them again. Only used with `serve --prompt-cache DIR`, because
//! it stores what people wrote. The idea comes from picolm's `--cache` and oxil's SSD tier.
use std::fs::{self, File};
use std::io::{BufReader, Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::thread::JoinHandle;
use std::time::SystemTime;

/// Shorter prompts are read again faster than they are worth a file.
pub const MIN_TOKENS: usize = 256;
const MAX_BYTES: u64 = 4 << 30;
const MAGIC: &[u8; 8] = b"BLKV0001";
/// Magic, fingerprint, token count, size and checksum of the rest.
const HEAD: usize = 40;

struct Entry {
    path: PathBuf,
    tokens: Vec<u32>,
    bytes: u64,
    used: SystemTime,
}

pub struct Store {
    dir: PathBuf,
    model: u64,
    entries: Vec<Entry>,
    writer: Option<JoinHandle<()>>,
}

/// Word-wise FNV-style hash: finds damage, not forgery.
fn hash(seed: u64, bytes: &[u8]) -> u64 {
    let mut h = seed ^ 0xCBF2_9CE4_8422_2325;
    let words = bytes.chunks_exact(8);
    let tail = words.remainder();
    for w in words {
        h = (h ^ u64::from_le_bytes(w.try_into().unwrap())).wrapping_mul(0x9E37_79B9_7F4A_7C15).rotate_left(29);
    }
    for &b in tail {
        h = (h ^ b as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15).rotate_left(29);
    }
    (h ^ (h >> 32)).wrapping_add(bytes.len() as u64)
}

/// Tells model files apart by size and by samples from the whole file, without reading all of it.
pub fn fingerprint(model: &Path) -> std::io::Result<u64> {
    let mut f = File::open(model)?;
    let len = f.metadata()?.len();
    let mut h = hash(len, &[]);
    const SAMPLES: u64 = 32;
    for i in 0..SAMPLES {
        f.seek(SeekFrom::Start(len.saturating_sub(64 << 10) / (SAMPLES - 1) * i))?;
        let mut part = Vec::new();
        (&f).take(64 << 10).read_to_end(&mut part)?;
        h = hash(h, &part);
    }
    Ok(h)
}

fn common(a: &[u32], b: &[u32]) -> usize {
    a.iter().zip(b).take_while(|(a, b)| a == b).count()
}

fn token_bytes(tokens: &[u32]) -> Vec<u8> {
    tokens.iter().flat_map(|t| t.to_le_bytes()).collect()
}

/// (tokens, size of the keys and values, checksum) if the file is whole and belongs to this model.
fn read_head(r: &mut impl Read, len: u64, model: u64) -> Option<(Vec<u32>, u64, u64)> {
    let mut head = [0u8; HEAD];
    r.read_exact(&mut head).ok()?;
    let word = |i: usize| u64::from_le_bytes(head[8 * i..8 * i + 8].try_into().unwrap());
    let (n, kv) = (word(2), word(3));
    if &head[..8] != MAGIC || word(1) != model || n > len / 4 || HEAD as u64 + n * 4 + kv != len {
        return None;
    }
    let mut raw = vec![0u8; n as usize * 4];
    r.read_exact(&mut raw).ok()?;
    Some((raw.chunks_exact(4).map(|b| u32::from_le_bytes(b.try_into().unwrap())).collect(), kv, word(4)))
}

impl Store {
    pub fn open(dir: &Path, model: &Path) -> Result<Self, String> {
        let fail = |e: std::io::Error| format!("--prompt-cache {}: {e}", dir.display());
        let mut make = fs::DirBuilder::new();
        make.recursive(true);
        #[cfg(unix)]
        std::os::unix::fs::DirBuilderExt::mode(&mut make, 0o700);
        make.create(dir).map_err(fail)?;
        let model = fingerprint(model).map_err(|e| e.to_string())?;
        let mut entries = Vec::new();
        for f in fs::read_dir(dir).map_err(fail)?.flatten() {
            let path = f.path();
            if path.extension().is_none_or(|e| e != "blkv") {
                continue;
            }
            let Ok(meta) = f.metadata() else { continue };
            // Files of other models count towards the limit, but are never offered.
            let tokens = File::open(&path).ok().and_then(|f| read_head(&mut BufReader::new(f), meta.len(), model)).map_or(Vec::new(), |h| h.0);
            entries.push(Entry { path, tokens, bytes: meta.len(), used: meta.modified().unwrap_or(SystemTime::UNIX_EPOCH) });
        }
        Ok(Self { dir: dir.into(), model, entries, writer: None })
    }

    /// The saved conversation that shares the longest start with `tokens`, if longer than `than`:
    /// its keys and values, its length and how much of it to use.
    pub fn find(&mut self, tokens: &[u32], than: usize, kv_bytes: impl Fn(usize) -> usize) -> Option<(Vec<u8>, usize, usize)> {
        let i = (0..self.entries.len()).max_by_key(|&i| common(&self.entries[i].tokens, tokens))?;
        let keep = common(&self.entries[i].tokens, tokens);
        if keep <= than || keep < MIN_TOKENS {
            return None;
        }
        self.settle();
        let e = &mut self.entries[i];
        let n = e.tokens.len();
        let read = || {
            let mut f = File::open(&e.path).ok()?;
            let (tokens, len, sum) = read_head(&mut f, e.bytes, self.model)?;
            if tokens != e.tokens || len != kv_bytes(n) as u64 {
                return None;
            }
            let mut kv = Vec::with_capacity(len as usize);
            f.take(len).read_to_end(&mut kv).ok()?;
            (kv.len() as u64 == len && hash(hash(self.model, &token_bytes(&tokens)), &kv) == sum).then_some(kv)
        };
        let Some(kv) = read() else {
            eprintln!("[serve] {} is damaged, removing it", e.path.display());
            self.remove(i);
            return None;
        };
        e.used = SystemTime::now();
        // Only the order of removal depends on it.
        let _ = File::options().append(true).open(&e.path).and_then(|f| f.set_modified(e.used));
        Some((kv, n, keep))
    }

    /// Writes in the background. Replaces a saved conversation that this one continues.
    pub fn save(&mut self, tokens: &[u32], kv: Vec<u8>) {
        self.settle();
        let bytes = (HEAD + tokens.len() * 4 + kv.len()) as u64;
        if tokens.len() < MIN_TOKENS || bytes > MAX_BYTES || self.entries.iter().any(|e| e.tokens.starts_with(tokens)) {
            return;
        }
        while let Some(i) = self.entries.iter().position(|e| !e.tokens.is_empty() && tokens.starts_with(&e.tokens)) {
            self.remove(i);
        }
        while self.entries.iter().map(|e| e.bytes).sum::<u64>() + bytes > MAX_BYTES {
            let oldest = (0..self.entries.len()).min_by_key(|&i| self.entries[i].used).unwrap();
            self.remove(oldest);
        }
        let raw = token_bytes(tokens);
        let path = self.dir.join(format!("{:016x}.blkv", hash(self.model, &raw)));
        self.entries.push(Entry { path: path.clone(), tokens: tokens.into(), bytes, used: SystemTime::now() });
        let model = self.model;
        self.writer = Some(std::thread::spawn(move || {
            let part = path.with_extension("part");
            let write = || {
                let mut open = File::options();
                open.write(true).create(true).truncate(true);
                #[cfg(unix)]
                std::os::unix::fs::OpenOptionsExt::mode(&mut open, 0o600);
                let mut f = open.open(&part)?;
                f.write_all(MAGIC)?;
                for v in [model, raw.len() as u64 / 4, kv.len() as u64, hash(hash(model, &raw), &kv)] {
                    f.write_all(&v.to_le_bytes())?;
                }
                f.write_all(&raw)?;
                f.write_all(&kv)?;
                fs::rename(&part, &path)
            };
            if let Err(e) = write() {
                eprintln!("[serve] cannot save a prompt: {e}");
                let _ = fs::remove_file(&part);
            }
        }));
    }

    /// Waits for the last save.
    fn settle(&mut self) {
        if let Some(w) = self.writer.take() {
            let _ = w.join();
        }
    }

    fn remove(&mut self, i: usize) {
        let _ = fs::remove_file(self.entries.swap_remove(i).path);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn saved_prompts_come_back_and_damaged_ones_do_not() {
        let dir = std::env::temp_dir().join(format!("brutal-llm-kv-{}", std::process::id()));
        fs::create_dir_all(&dir).unwrap();
        let (model, other) = (dir.join("model"), dir.join("other"));
        fs::write(&model, vec![1u8; 100_000]).unwrap();
        fs::write(&other, vec![2u8; 100_000]).unwrap();
        let size = |n: usize| n * 8;
        let tokens: Vec<u32> = (0..300).collect();
        let kv: Vec<u8> = (0..size(300)).map(|i| i as u8).collect();
        let mut s = Store::open(&dir, &model).unwrap();
        s.save(&tokens[..200], vec![0; size(200)]);
        assert!(s.entries.is_empty(), "too short to keep");
        s.save(&tokens, kv.clone());
        s.settle();

        // After a restart, for a prompt that differs from token 280 on.
        let mut s = Store::open(&dir, &model).unwrap();
        let mut ask = tokens.clone();
        ask[280] = 9999;
        assert_eq!(s.find(&ask, 0, size), Some((kv.clone(), 300, 280)));
        assert_eq!(s.find(&ask, 280, size), None, "memory already has as much");
        assert_eq!(Store::open(&dir, &other).unwrap().find(&ask, 0, size), None, "another model");

        // A continuation takes the place of what it continues.
        let longer: Vec<u32> = (0..320).collect();
        s.save(&longer, vec![7; size(320)]);
        s.settle();
        assert_eq!(s.entries.len(), 1);

        let file = s.entries[0].path.clone();
        let good = fs::read(&file).unwrap();
        let mut flipped = good.clone();
        *flipped.last_mut().unwrap() ^= 1;
        for bad in [&flipped[..], &good[..good.len() - 1], &good[..20]] {
            fs::write(&file, bad).unwrap();
            assert_eq!(Store::open(&dir, &model).unwrap().find(&longer, 0, size), None);
        }
        fs::remove_dir_all(&dir).unwrap();
    }
}
