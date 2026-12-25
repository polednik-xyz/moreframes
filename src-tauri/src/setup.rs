//! First start: downloads everything listed in runtime.json from its official source and installs it.
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::fs::{self, File, OpenOptions};
use std::io::{self, Read, Write};
use std::os::windows::fs::OpenOptionsExt;
use std::os::windows::process::CommandExt;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicU8, Ordering::Relaxed};
use std::sync::Mutex;
use std::thread;
use std::time::Duration;
use tauri::{AppHandle, Emitter};

const MANIFEST: &str = include_str!("../../runtime.json");
const SPACE: u64 = 10_000_000_000; // the downloads and the installed files exist side by side for a moment
pub const NO_WINDOW: u32 = 0x0800_0000;

static RUNNING: AtomicBool = AtomicBool::new(false);
static STOP: AtomicBool = AtomicBool::new(false);

#[derive(Deserialize)]
struct Part {
    id: String,
    title: String,
    host: String,
    files: Vec<Item>,
}

#[derive(Deserialize)]
struct Item {
    name: String,
    url: String,
    size: u64,
    sha256: String,
}

#[derive(Serialize)]
pub struct Row {
    id: String,
    title: String,
    host: String,
    size: u64,
}

#[derive(Clone, Serialize)]
struct Progress {
    got: Vec<u64>,
    stage: Vec<u8>, // 0 waiting, 1 downloading, 2 checking, 3 downloaded
    phase: &'static str,
    error: Option<String>,
}

fn parts() -> Vec<Part> {
    serde_json::from_str(MANIFEST).expect("runtime.json is checked at build time")
}

/// A short path on purpose: PyTorch fails to load from very long Windows paths.
/// MOREFRAMES_HOME is for development. Setup deletes folders in here, so it never uses the given folder itself.
pub fn home() -> PathBuf {
    std::env::var_os("MOREFRAMES_HOME").map(|p| PathBuf::from(p).join("MoreFrames")).unwrap_or_else(|| {
        PathBuf::from(std::env::var_os("USERPROFILE").unwrap_or_default()).join(".moreframes")
    })
}

/// The installed Python, or another one for development.
pub fn python() -> PathBuf {
    std::env::var_os("MOREFRAMES_PYTHON").map(PathBuf::from).unwrap_or_else(|| home().join("python/python.exe"))
}

/// Changes whenever one of the files does, which makes the app install the new ones.
fn stamp() -> String {
    hex(&Sha256::digest(parts().iter().flat_map(|p| &p.files).map(|f| f.sha256.as_str()).collect::<String>()))
}

fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}

pub fn ready() -> bool {
    std::env::var_os("MOREFRAMES_PYTHON").is_some()
        || (python().exists() && fs::read_to_string(home().join("runtime.txt")).is_ok_and(|s| s == stamp()))
}

pub fn rows() -> Vec<Row> {
    parts()
        .into_iter()
        .map(|p| Row {
            host: p.host,
            size: p.files.iter().map(|f| f.size).sum(),
            id: p.id,
            title: p.title,
        })
        .collect()
}

pub fn cancel() {
    STOP.store(true, Relaxed);
}

/// Runs in its own thread and reports with "setup" events.
pub fn install(app: AppHandle) {
    if RUNNING.swap(true, Relaxed) {
        return;
    }
    STOP.store(false, Relaxed);
    thread::spawn(move || {
        let parts = parts();
        let got: Vec<AtomicU64> = parts.iter().map(|_| AtomicU64::new(0)).collect();
        let stage: Vec<AtomicU8> = parts.iter().map(|_| AtomicU8::new(0)).collect();
        let finished = AtomicBool::new(false);
        let phase = Mutex::new("download");
        let send = |phase, error| {
            let _ = app.emit("setup", Progress {
                got: got.iter().map(|n| n.load(Relaxed)).collect(),
                stage: stage.iter().map(|n| n.load(Relaxed)).collect(),
                phase,
                error,
            });
        };
        let result = thread::scope(|s| {
            s.spawn(|| {
                while !finished.load(Relaxed) {
                    let now = *phase.lock().unwrap();
                    send(now, None);
                    thread::sleep(Duration::from_millis(150));
                }
            });
            let result = download_all(&parts, &got, &stage).and_then(|_| {
                *phase.lock().unwrap() = "install";
                unpack(&parts)
            });
            finished.store(true, Relaxed);
            result
        });
        RUNNING.store(false, Relaxed);
        match result {
            Ok(()) => send("done", None),
            Err(_) if STOP.load(Relaxed) => send("stopped", None),
            Err(e) => send("error", Some(e)),
        }
    });
}

fn download_all(parts: &[Part], got: &[AtomicU64], stage: &[AtomicU8]) -> Result<(), String> {
    let folder = home().join("downloads");
    fs::create_dir_all(&folder).map_err(|e| format!("{} could not be created: {e}", folder.display()))?;
    if fs4::available_space(&folder).is_ok_and(|free| free < SPACE) {
        return Err("There is not enough free space. The setup needs about 10 GB for a moment and keeps about 5 GB.".into());
    }
    let left: Vec<AtomicU64> = parts.iter().map(|p| AtomicU64::new(p.files.len() as u64)).collect();
    let mut queue: Vec<(usize, &Item)> =
        parts.iter().enumerate().flat_map(|(i, p)| p.files.iter().map(move |f| (i, f))).collect();
    queue.sort_by_key(|(_, f)| f.size); // taken from the end, so the largest start first
    let (queue, failure) = (Mutex::new(queue), Mutex::new(None));
    thread::scope(|s| {
        for _ in 0..4 {
            s.spawn(|| loop {
                let next = queue.lock().unwrap().pop();
                let Some((i, item)) = next else { break };
                if failure.lock().unwrap().is_some() || STOP.load(Relaxed) {
                    break;
                }
                stage[i].fetch_max(1, Relaxed);
                match download(item, &folder, &got[i], &stage[i]) {
                    Ok(()) => {
                        if left[i].fetch_sub(1, Relaxed) == 1 {
                            stage[i].store(3, Relaxed);
                        }
                    }
                    Err(e) => {
                        failure.lock().unwrap().get_or_insert(e);
                    }
                }
            });
        }
    });
    if STOP.load(Relaxed) {
        return Err("stopped".into());
    }
    failure.into_inner().unwrap().map_or(Ok(()), Err)
}

/// Continues where an interrupted download ended, and accepts a file only with the right checksum.
fn download(item: &Item, folder: &Path, got: &AtomicU64, stage: &AtomicU8) -> Result<(), String> {
    let done = folder.join(&item.name);
    if fs::metadata(&done).is_ok_and(|m| m.len() == item.size) {
        got.fetch_add(item.size, Relaxed);
        return Ok(()); // checked below before it got this name, and once more in `hold`
    }
    let part = folder.join(format!("{}.part", item.name));
    let mut last = String::new();
    for attempt in 0..6 {
        if attempt > 0 {
            thread::sleep(Duration::from_secs(1 << attempt.min(4)));
        }
        if STOP.load(Relaxed) {
            return Err("stopped".into());
        }
        let mut had = fs::metadata(&part).map_or(0, |m| m.len());
        if had > item.size {
            let _ = fs::remove_file(&part);
            had = 0;
        }
        let added = AtomicU64::new(0);
        let count = |n: u64| {
            added.fetch_add(n, Relaxed);
            got.fetch_add(n, Relaxed);
        };
        count(had);
        match fetch(item, &part, had, &count) {
            Ok(()) if STOP.load(Relaxed) => return Err("stopped".into()),
            Ok(()) => {
                if item.size > 50_000_000 {
                    stage.store(2, Relaxed);
                }
                if checksum(&part).is_ok_and(|sum| sum == item.sha256) {
                    return fs::rename(&part, &done).map_err(|e| e.to_string());
                }
                stage.store(1, Relaxed);
                let _ = fs::remove_file(&part);
                last = "the file does not match its checksum".into();
            }
            Err(e) => last = e,
        }
        got.fetch_sub(added.load(Relaxed), Relaxed);
    }
    Err(format!("{} could not be downloaded: {last}. Check the connection and try again, it continues where it stopped.", item.name))
}

fn fetch(item: &Item, part: &Path, had: u64, count: &dyn Fn(u64)) -> Result<(), String> {
    if had == item.size {
        return Ok(());
    }
    let agent: ureq::Agent = ureq::Agent::config_builder()
        .timeout_connect(Some(Duration::from_secs(20)))
        .timeout_recv_response(Some(Duration::from_secs(30)))
        .timeout_per_read(Some(Duration::from_secs(30)))
        .https_only(true)
        .build()
        .into();
    let mut request = agent.get(&item.url).header("User-Agent", "MoreFrames");
    if had > 0 {
        request = request.header("Range", format!("bytes={had}-"));
    }
    let mut response = request.call().map_err(|e| e.to_string())?;
    if had > 0 && response.status() != 206 {
        let _ = fs::remove_file(part);
        return Err("the server cannot continue an interrupted download".into());
    }
    let mut file = OpenOptions::new().create(true).append(true).open(part).map_err(|e| e.to_string())?;
    let mut body = response.body_mut().as_reader();
    let (mut buffer, mut size) = (vec![0; 1 << 18], had);
    while !STOP.load(Relaxed) {
        let n = body.read(&mut buffer).map_err(|e| e.to_string())?;
        if n == 0 {
            return if size == item.size { Ok(()) } else { Err("the connection was interrupted".into()) };
        }
        size += n as u64;
        if size > item.size {
            drop(file);
            let _ = fs::remove_file(part);
            return Err("the file is larger than expected".into());
        }
        file.write_all(&buffer[..n]).map_err(|e| e.to_string())?;
        count(n as u64);
    }
    Ok(())
}

fn checksum(path: &Path) -> io::Result<String> {
    let (mut file, mut hash) = (File::open(path)?, Sha256::new());
    let mut buffer = vec![0; 1 << 20];
    loop {
        match file.read(&mut buffer)? {
            0 => return Ok(hex(&hash.finalize())),
            n => hash.update(&buffer[..n]),
        }
    }
}

/// The new Python replaces the old one only when it is complete. If a step fails, the app offers setup again.
fn unpack(parts: &[Part]) -> Result<(), String> {
    let (home, downloads) = (home(), home().join("downloads"));
    let (new, bin, cache) = (home.join("python-new"), home.join("bin"), home.join("cache"));
    let fail = |what: &str, e: &dyn std::fmt::Display| format!("{what} could not be installed: {e}");
    let held = parts.iter().flat_map(|p| &p.files).map(|f| hold(f, &downloads)).collect::<Result<Vec<_>, _>>()?;
    let _ = fs::remove_file(home.join("runtime.txt")); // from here on nothing counts as ready until the last step
    let _ = fs::remove_dir_all(&new);
    fs::create_dir_all(&bin).map_err(|e| fail("The runtime", &e))?;

    let files: Vec<PathBuf> = parts.iter().flat_map(|p| &p.files).map(|f| downloads.join(&f.name)).collect();
    let ending = |end: &str| files.iter().filter(|f| f.to_string_lossy().ends_with(end)).collect::<Vec<_>>();
    for archive in ending(".tar.gz") {
        let file = File::open(archive).map_err(|e| fail("Python", &e))?;
        let mut tar = tar::Archive::new(flate2::read::GzDecoder::new(io::BufReader::new(file)));
        tar.unpack(&new).map_err(|e| fail("Python", &e))?; // makes python-new\python
    }
    for archive in ending(".zip") {
        programs(archive, &bin).map_err(|e| fail("FFmpeg", &e))?;
    }
    let mut uv = Command::new(bin.join("uv.exe"));
    for (name, _) in std::env::vars_os().filter(|(n, _)| n.to_string_lossy().to_uppercase().starts_with("UV_")) {
        uv.env_remove(name); // the user's own settings for uv must not change this
    }
    let output = uv
        .args(["pip", "install", "--offline", "--no-index", "--no-deps", "--no-config", "--python"])
        .arg(new.join("python/python.exe"))
        .args(ending(".whl"))
        .env("UV_CACHE_DIR", &cache)
        .creation_flags(NO_WINDOW)
        .output()
        .map_err(|e| fail("The libraries", &e))?;
    if !output.status.success() {
        return Err(fail("The libraries", &String::from_utf8_lossy(&output.stderr).trim()));
    }
    let (current, old) = (home.join("python"), home.join("python-old"));
    let _ = fs::remove_dir_all(&old);
    if current.exists() {
        fs::rename(&current, &old).map_err(|e| fail("The update", &e))?; // all or nothing, unlike deleting it
    }
    fs::rename(new.join("python"), &current).map_err(|e| fail("The runtime", &e))?;
    fs::write(home.join("runtime.txt"), stamp()).map_err(|e| fail("The runtime", &e))?;
    drop(held);
    for folder in [new, old, cache, downloads] {
        let _ = fs::remove_dir_all(folder);
    }
    Ok(())
}

/// Checks a file right before use and keeps it open, so that nothing can change it until it is installed.
fn hold(item: &Item, folder: &Path) -> Result<File, String> {
    let path = folder.join(&item.name);
    let read_only = 1; // what other programs may do with it meanwhile
    let file = OpenOptions::new().read(true).share_mode(read_only).open(&path).map_err(|e| format!("{}: {e}", item.name))?;
    if checksum(&path).is_ok_and(|sum| sum == item.sha256) {
        return Ok(file);
    }
    drop(file);
    let _ = fs::remove_file(&path);
    Err(format!("{} does not match its checksum. Try again to download it once more.", item.name))
}

/// Takes only the programs the app runs out of a zip.
fn programs(archive: &Path, bin: &Path) -> Result<(), String> {
    let file = File::open(archive).map_err(|e| e.to_string())?;
    let mut zip = zip::ZipArchive::new(io::BufReader::new(file)).map_err(|e| e.to_string())?;
    for i in 0..zip.len() {
        let mut entry = zip.by_index(i).map_err(|e| e.to_string())?;
        let name = entry.name().rsplit('/').next().unwrap_or_default().to_string();
        if ["ffmpeg.exe", "ffprobe.exe", "uv.exe"].contains(&name.as_str()) {
            let mut out = File::create(bin.join(name)).map_err(|e| e.to_string())?;
            io::copy(&mut entry, &mut out).map_err(|e| e.to_string())?;
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn manifest_is_complete() {
        for item in parts().iter().flat_map(|p| &p.files) {
            assert!(item.url.starts_with("https://") && item.size > 0 && item.sha256.len() == 64, "{}", item.name);
            assert!(!item.name.contains(['/', '\\']));
        }
    }

    #[test]
    fn refuses_a_changed_file() {
        let folder = std::env::temp_dir().join(format!("moreframes-test-{}", std::process::id()));
        fs::create_dir_all(&folder).unwrap();
        let item = Item { name: "a.whl".into(), url: String::new(), size: 4, sha256: hex(&Sha256::digest("good")) };
        fs::write(folder.join("a.whl"), "good").unwrap();
        let held = hold(&item, &folder).unwrap();
        assert!(fs::write(folder.join("a.whl"), "evil").is_err(), "it must be locked while it is in use");
        drop(held);
        fs::write(folder.join("a.whl"), "evil").unwrap();
        assert!(hold(&item, &folder).is_err() && !folder.join("a.whl").exists());
        fs::remove_dir(&folder).unwrap();
    }

    /// The real thing, about 3.4 GB: set MOREFRAMES_HOME to an empty folder, then cargo test -- --ignored
    #[test]
    #[ignore]
    fn installs_everything() {
        assert!(std::env::var_os("MOREFRAMES_HOME").is_some(), "set MOREFRAMES_HOME first");
        let parts = parts();
        let got: Vec<AtomicU64> = parts.iter().map(|_| AtomicU64::new(0)).collect();
        let stage: Vec<AtomicU8> = parts.iter().map(|_| AtomicU8::new(0)).collect();
        download_all(&parts, &got, &stage).unwrap();
        for (part, got) in parts.iter().zip(&got) {
            assert_eq!(got.load(Relaxed), part.files.iter().map(|f| f.size).sum::<u64>(), "{}", part.title);
        }
        unpack(&parts).unwrap();
        assert!(ready());
    }
}
