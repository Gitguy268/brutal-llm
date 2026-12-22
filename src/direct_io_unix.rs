// Changed for brutal-llm in 2026; see NOTICE.
//! Tier 2 on Linux: async `O_DIRECT` reader with the same wave interface as the Win32 one.
//!
//! Overlapped `ReadFile` is emulated with blocking `pread` calls on one process-wide pool of
//! I/O threads (std only, no io_uring dependency). Threads are spawned on demand, up to MAX_QD.

use std::collections::VecDeque;
use std::ffi::c_void;
use std::fs::{File, OpenOptions};
use std::io::ErrorKind;
use std::os::unix::fs::{FileExt, OpenOptionsExt};
use std::path::Path;
use std::ptr;
use std::sync::{Arc, Condvar, Mutex};

use crate::tiered::{DirectReadRaw, DirectReadReq, MAX_QD, SECTOR_ALIGN};

#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
const O_DIRECT: i32 = 0o40000;
#[cfg(all(target_os = "linux", target_arch = "aarch64"))]
const O_DIRECT: i32 = 0o200000;
#[cfg(not(all(
    target_os = "linux",
    any(target_arch = "x86_64", target_arch = "aarch64")
)))]
const O_DIRECT: i32 = 0;

unsafe extern "C" {
    fn mmap(addr: *mut c_void, len: usize, prot: i32, flags: i32, fd: i32, off: i64)
    -> *mut c_void;
    fn munmap(addr: *mut c_void, len: usize) -> i32;
    #[cfg(target_os = "macos")]
    fn fcntl(fd: i32, cmd: i32, ...) -> i32;
}

/// Zeroed, page-aligned anonymous memory. Returns null on failure, like `VirtualAlloc`.
pub fn page_alloc(bytes: usize) -> *mut u8 {
    const PROT_READ_WRITE: i32 = 1 | 2;
    const MAP_PRIVATE: i32 = 0x02;
    #[cfg(target_os = "linux")]
    const MAP_ANONYMOUS: i32 = 0x20;
    #[cfg(not(target_os = "linux"))]
    const MAP_ANONYMOUS: i32 = 0x1000;
    let p = unsafe {
        mmap(
            ptr::null_mut(),
            bytes,
            PROT_READ_WRITE,
            MAP_PRIVATE | MAP_ANONYMOUS,
            -1,
            0,
        )
    };
    if p as isize == -1 {
        ptr::null_mut()
    } else {
        p as *mut u8
    }
}

/// # Safety
/// `p` must come from `page_alloc(bytes)` and must not be used afterwards.
pub unsafe fn page_free(p: *mut u8, bytes: usize) {
    unsafe {
        munmap(p as *mut c_void, bytes);
    }
}

/// Completion state for the single wave a reader can have in flight.
#[derive(Default)]
struct Wave {
    state: Mutex<WaveState>,
    done: Condvar,
}

#[derive(Default)]
struct WaveState {
    remaining: usize,
    bytes: u64,
    error: Option<String>,
}

struct Job {
    file: Arc<File>,
    offset: u64,
    dst: *mut u8,
    len: usize,
    /// Bytes the caller actually needs; the sector-rounded tail may legitimately pass EOF.
    required: usize,
    is_direct: bool,
    wave: Arc<Wave>,
}

// `dst` stays valid and unaliased until the wave completes: the reader waits for it before
// touching, freeing or resizing any buffer.
unsafe impl Send for Job {}

impl Job {
    fn run(self) {
        let result = self.read();
        let mut st = self.wave.state.lock().unwrap();
        match result {
            Ok(n) => st.bytes += n as u64,
            Err(e) => st.error = Some(e),
        }
        st.remaining -= 1;
        if st.remaining == 0 {
            self.wave.done.notify_all();
        }
    }

    fn read(&self) -> Result<usize, String> {
        let buf = unsafe { std::slice::from_raw_parts_mut(self.dst, self.len) };
        let mut got = 0usize;
        while got < self.len {
            match self.file.read_at(&mut buf[got..], self.offset + got as u64) {
                Ok(0) => break,
                Ok(n) => {
                    got += n;
                    // Under O_DIRECT, a partial sector means EOF; continuing would be a misaligned direct read.
                    // In buffered fallback mode, short reads may occur before EOF so keep looping until Ok(0).
                    if self.is_direct && got % SECTOR_ALIGN != 0 {
                        break;
                    }
                }
                Err(e) if e.kind() == ErrorKind::Interrupted => {}
                Err(e) => {
                    return Err(format!(
                        "DirectNvmeReader read of {} bytes at {} failed: {e}",
                        self.len, self.offset
                    ));
                }
            }
        }
        if got < self.required {
            return Err(format!(
                "DirectNvmeReader short read at {}: got {got} of {} bytes (truncated file?)",
                self.offset, self.required
            ));
        }
        Ok(got)
    }
}

struct Pool {
    state: Mutex<PoolState>,
    work: Condvar,
}

struct PoolState {
    queue: VecDeque<Job>,
    idle: usize,
    threads: usize,
}

static POOL: Pool = Pool {
    state: Mutex::new(PoolState {
        queue: VecDeque::new(),
        idle: 0,
        threads: 0,
    }),
    work: Condvar::new(),
};

impl Pool {
    fn submit(&'static self, jobs: Vec<Job>) -> Result<(), String> {
        let mut st = self.state.lock().unwrap();
        let wanted = (st.queue.len() + jobs.len()).saturating_sub(st.idle);
        for _ in 0..wanted.min(MAX_QD - st.threads) {
            match std::thread::Builder::new()
                .name("nvme-io".into())
                .spawn(move || self.worker())
            {
                Ok(_) => st.threads += 1,
                // Fewer threads only lowers the queue depth; none at all would hang the wave.
                Err(e) if st.threads == 0 => {
                    return Err(format!("cannot spawn NVMe I/O thread: {e}"));
                }
                Err(_) => break,
            }
        }
        st.queue.extend(jobs);
        drop(st);
        self.work.notify_all();
        Ok(())
    }

    fn worker(&self) {
        let mut st = self.state.lock().unwrap();
        loop {
            if let Some(job) = st.queue.pop_front() {
                drop(st);
                job.run();
                st = self.state.lock().unwrap();
            } else {
                st.idle += 1;
                st = self.work.wait(st).unwrap();
                st.idle -= 1;
            }
        }
    }
}

pub struct DirectNvmeReader {
    file: Arc<File>,
    is_direct: bool,
    bounce_bufs: [*mut u8; MAX_QD],
    bounce_cap: usize,
    wave: Arc<Wave>,
    pending_n: usize,
    pending_skips: [usize; MAX_QD],
    pub total_bytes_read: u64,
}

unsafe impl Send for DirectNvmeReader {}

/// Sector-aligned `(offset, head_skip, length)` covering `len` bytes at `off`.
fn align_range(off: u64, len: usize) -> (u64, usize, usize) {
    let head_skip = (off % SECTOR_ALIGN as u64) as usize;
    (
        off - head_skip as u64,
        head_skip,
        (head_skip + len).next_multiple_of(SECTOR_ALIGN),
    )
}

impl DirectNvmeReader {
    pub fn open(path: &Path, max_read_bytes: usize) -> Result<Self, String> {
        let direct = OpenOptions::new()
            .read(true)
            .custom_flags(O_DIRECT)
            .open(path);
        let (file, is_direct) = match direct {
            Ok(f) => (f, O_DIRECT != 0),
            Err(e) if e.kind() == ErrorKind::InvalidInput => {
                eprintln!(
                    "warning: filesystem has no O_DIRECT support, using the page cache for {path:?}"
                );
                let f = File::open(path)
                    .map_err(|e| format!("DirectNvmeReader open failed for {path:?}: {e}"))?;
                (f, false)
            }
            Err(e) => return Err(format!("DirectNvmeReader open failed for {path:?}: {e}")),
        };
        // macOS has no O_DIRECT; F_NOCACHE keeps streamed experts out of the page cache.
        #[cfg(target_os = "macos")]
        unsafe {
            use std::os::unix::io::AsRawFd;
            const F_NOCACHE: i32 = 48;
            fcntl(file.as_raw_fd(), F_NOCACHE, 1);
        }
        let mut reader = Self {
            file: Arc::new(file),
            is_direct,
            bounce_bufs: [ptr::null_mut(); MAX_QD],
            bounce_cap: 0,
            wave: Arc::default(),
            pending_n: 0,
            pending_skips: [0; MAX_QD],
            total_bytes_read: 0,
        };
        // Zero-copy users pass 0 and never pay for bounce buffers.
        if max_read_bytes > 0 {
            reader.ensure_cap(max_read_bytes + 2 * SECTOR_ALIGN)?;
        }
        Ok(reader)
    }

    fn free_bounce_bufs(&mut self) {
        for p in &mut self.bounce_bufs {
            if !p.is_null() {
                unsafe { page_free(*p, self.bounce_cap) };
                *p = ptr::null_mut();
            }
        }
        self.bounce_cap = 0;
    }

    fn ensure_cap(&mut self, needed: usize) -> Result<(), String> {
        if needed <= self.bounce_cap {
            return Ok(());
        }
        self.free_bounce_bufs();
        self.bounce_cap = needed.next_multiple_of(SECTOR_ALIGN);
        for i in 0..MAX_QD {
            self.bounce_bufs[i] = page_alloc(self.bounce_cap);
            if self.bounce_bufs[i].is_null() {
                let cap = self.bounce_cap;
                self.free_bounce_bufs();
                return Err(format!("mmap failed for NVMe bounce buffer ({cap} bytes)"));
            }
        }
        Ok(())
    }

    /// `reads` holds `(file_offset, exact_len, aligned destination)`.
    fn submit(
        &mut self,
        reads: impl ExactSizeIterator<Item = (u64, usize, *mut u8)>,
    ) -> Result<(), String> {
        let n = reads.len();
        let jobs: Vec<Job> = reads
            .enumerate()
            .map(|(b, (off, exact_len, dst))| {
                let (offset, head_skip, len) = align_range(off, exact_len);
                self.pending_skips[b] = head_skip;
                Job {
                    file: self.file.clone(),
                    offset,
                    dst,
                    len,
                    required: head_skip + exact_len,
                    is_direct: self.is_direct,
                    wave: self.wave.clone(),
                }
            })
            .collect();
        *self.wave.state.lock().unwrap() = WaveState {
            remaining: n,
            bytes: 0,
            error: None,
        };
        POOL.submit(jobs)?;
        self.pending_n = n;
        Ok(())
    }

    fn wait(&mut self) -> Result<u64, String> {
        if self.pending_n == 0 {
            return Ok(0);
        }
        self.pending_n = 0;
        let mut st = self
            .wave
            .done
            .wait_while(self.wave.state.lock().unwrap(), |s| s.remaining > 0)
            .unwrap();
        if let Some(e) = st.error.take() {
            return Err(e);
        }
        self.total_bytes_read += st.bytes;
        Ok(st.bytes)
    }

    /// Non-blocking submit of up to MAX_QD reads through the bounce buffers.
    pub fn submit_wave(&mut self, reqs: &[DirectReadReq<'_>]) -> Result<usize, String> {
        assert_eq!(self.pending_n, 0, "Previous NVMe wave was not completed");
        let reqs = &reqs[..reqs.len().min(MAX_QD)];
        let Some(max_aligned) = reqs
            .iter()
            .map(|r| align_range(r.file_offset, r.dst.len()).2)
            .max()
        else {
            return Ok(0);
        };
        self.ensure_cap(max_aligned)?;
        let bufs = self.bounce_bufs;
        self.submit(
            reqs.iter()
                .zip(bufs)
                .map(|(r, buf)| (r.file_offset, r.dst.len(), buf)),
        )?;
        Ok(reqs.len())
    }

    /// Complete the wave submitted by `submit_wave` and copy it into `reqs`.
    pub fn finish_wave(&mut self, reqs: &mut [DirectReadReq<'_>]) -> Result<u64, String> {
        let n = self.pending_n;
        let bytes = self.wait()?;
        for (b, r) in reqs[..n].iter_mut().enumerate() {
            let len = r.dst.len();
            assert!(self.pending_skips[b] + len <= self.bounce_cap);
            let src = unsafe {
                std::slice::from_raw_parts(self.bounce_bufs[b].add(self.pending_skips[b]), len)
            };
            r.dst.copy_from_slice(src);
        }
        Ok(bytes)
    }

    /// Zero-copy submit of up to MAX_QD reads straight into 4096-byte aligned slots.
    /// Returns `(submitted_count, head_skips)`.
    pub fn submit_direct_wave(
        &mut self,
        reqs: &[DirectReadRaw],
    ) -> Result<(usize, [u16; MAX_QD]), String> {
        assert_eq!(self.pending_n, 0, "Previous NVMe wave was not completed");
        let reqs = &reqs[..reqs.len().min(MAX_QD)];
        let mut skips = [0u16; MAX_QD];
        if reqs.is_empty() {
            return Ok((0, skips));
        }
        for (skip, r) in skips.iter_mut().zip(reqs) {
            let (_, head_skip, len) = align_range(r.file_offset, r.exact_len);
            if r.raw_dst.is_null() || (r.raw_dst as usize) % SECTOR_ALIGN != 0 {
                return Err(format!(
                    "DirectNvmeReader raw_dst ({:p}) is null or not {SECTOR_ALIGN}-byte aligned",
                    r.raw_dst
                ));
            }
            if len > r.raw_cap {
                return Err(format!(
                    "DirectNvmeReader aligned read ({len} B) exceeds raw_cap ({} B)",
                    r.raw_cap
                ));
            }
            *skip = head_skip as u16;
        }
        self.submit(reqs.iter().map(|r| (r.file_offset, r.exact_len, r.raw_dst)))?;
        Ok((reqs.len(), skips))
    }

    /// Complete the wave submitted by `submit_direct_wave`.
    pub fn finish_direct_wave(&mut self) -> Result<u64, String> {
        self.wait()
    }
}

impl Drop for DirectNvmeReader {
    fn drop(&mut self) {
        // In-flight reads still write into our (or the caller's) buffers.
        let _ = self.wait();
        self.free_bounce_bufs();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn temp_file(name: &str, data: &[u8]) -> std::path::PathBuf {
        let path = std::env::temp_dir().join(format!("brutal_{name}_{}.bin", std::process::id()));
        std::fs::write(&path, data).unwrap();
        path
    }

    fn xorshift(x: &mut u64) -> u64 {
        *x ^= *x << 13;
        *x ^= *x >> 7;
        *x ^= *x << 17;
        *x
    }

    /// Several readers issue random unaligned waves at once; every byte must match the file.
    /// Set TMPDIR to a real disk to exercise O_DIRECT on that filesystem.
    #[test]
    fn concurrent_waves_are_byte_exact() {
        const MAX_LEN: usize = 300_000;
        let mut seed = 0x9E37_79B9_7F4A_7C15u64;
        let data: Vec<u8> = (0..4_000_003)
            .flat_map(|_| xorshift(&mut seed).to_le_bytes())
            .collect();
        let path = temp_file("waves", &data);
        std::thread::scope(|s| {
            for t in 1..=4u64 {
                let (data, path) = (&data, &path);
                s.spawn(move || {
                    let mut rng = t * 0x1234_5678_9ABC_DEF1;
                    let mut reader = DirectNvmeReader::open(path, 0).unwrap();
                    let cap = (MAX_LEN + 2 * SECTOR_ALIGN).next_multiple_of(SECTOR_ALIGN);
                    let arena = page_alloc(cap * MAX_QD);
                    for _ in 0..50 {
                        let n = 1 + xorshift(&mut rng) as usize % MAX_QD;
                        let ranges: Vec<(usize, usize)> = (0..n)
                            .map(|_| {
                                let len = 1 + xorshift(&mut rng) as usize % MAX_LEN;
                                (xorshift(&mut rng) as usize % (data.len() - len), len)
                            })
                            .collect();

                        let raw: Vec<DirectReadRaw> = ranges
                            .iter()
                            .enumerate()
                            .map(|(i, &(off, len))| DirectReadRaw {
                                file_offset: off as u64,
                                raw_dst: unsafe { arena.add(i * cap) },
                                raw_cap: cap,
                                exact_len: len,
                            })
                            .collect();
                        let (_, skips) = reader.submit_direct_wave(&raw).unwrap();
                        reader.finish_direct_wave().unwrap();
                        for (i, &(off, len)) in ranges.iter().enumerate() {
                            let p = unsafe { arena.add(i * cap + skips[i] as usize) };
                            let got = unsafe { std::slice::from_raw_parts(p, len) };
                            assert!(
                                got == &data[off..off + len],
                                "direct mismatch at {off}+{len}"
                            );
                        }

                        let mut out: Vec<Vec<u8>> = ranges.iter().map(|r| vec![0; r.1]).collect();
                        let mut reqs: Vec<DirectReadReq> = out
                            .iter_mut()
                            .zip(&ranges)
                            .map(|(dst, r)| DirectReadReq {
                                file_offset: r.0 as u64,
                                dst,
                            })
                            .collect();
                        reader.read_batch(&mut reqs).unwrap();
                        for (got, &(off, len)) in out.iter().zip(&ranges) {
                            assert!(
                                got == &data[off..off + len],
                                "bounce mismatch at {off}+{len}"
                            );
                        }
                    }
                    drop(reader);
                    unsafe { page_free(arena, cap * MAX_QD) };
                });
            }
        });
        std::fs::remove_file(&path).unwrap();
    }

    #[test]
    fn truncated_file_is_an_error_and_reader_recovers() {
        let path = temp_file("short", &[7u8; 10_000]);
        let mut reader = DirectNvmeReader::open(&path, 4096).unwrap();
        let mut buf = [0u8; 5000];
        let past_end = &mut [DirectReadReq {
            file_offset: 6000,
            dst: &mut buf,
        }];
        assert!(reader.read_batch(past_end).is_err());
        let to_end = &mut [DirectReadReq {
            file_offset: 5000,
            dst: &mut buf,
        }];
        reader.read_batch(to_end).unwrap();
        assert_eq!(buf, [7u8; 5000]);
        std::fs::remove_file(&path).unwrap();
    }
}
