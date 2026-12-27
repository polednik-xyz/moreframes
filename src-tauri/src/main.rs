#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

mod engine;
mod setup;
mod update;

use engine::Engine;
use serde_json::{json, Value};
use std::path::{Path, PathBuf};
use tauri::utils::config::WindowEffectsConfig;
use tauri::window::Effect;
use tauri::{path::BaseDirectory, AppHandle, Manager, RunEvent, State};
use tauri_plugin_dialog::DialogExt;
use tauri_plugin_opener::OpenerExt;

const VIDEO: [&str; 6] = ["mp4", "mov", "mkv", "webm", "avi", "m4v"];

/// What the page needs before it can draw anything.
#[tauri::command]
fn hello() -> Value {
    json!({
        "glass": has_glass(), "ready": setup::ready(), "parts": setup::rows(),
        "home": setup::home().display().to_string(), "version": env!("CARGO_PKG_VERSION"),
        "files": std::env::args_os().skip(1).filter_map(|a| std::path::absolute(a).ok()).filter(|p| is_video(p)).collect::<Vec<_>>(),
    })
}

#[tauri::command]
fn install(app: AppHandle) {
    setup::install(app);
}

#[tauri::command]
fn cancel_install() {
    setup::cancel();
}

#[tauri::command(async)]
fn call(app: AppHandle, engine: State<Engine>, method: String, args: Value) -> Result<Value, String> {
    let script = app.path().resolve("worker.py", BaseDirectory::Resource).map_err(|e| e.to_string())?;
    // Windows returns this path with a \\?\ prefix, which Python does not handle everywhere.
    let folder = script.parent().unwrap().to_string_lossy().trim_start_matches(r"\\?\").to_string();
    engine.call(Path::new(&folder), &method, args)
}

#[tauri::command(async)]
fn pick(app: AppHandle) -> Vec<PathBuf> {
    let files = app.dialog().file().add_filter("Video", &VIDEO).blocking_pick_files().unwrap_or_default();
    files.into_iter().filter_map(|f| f.into_path().ok()).collect()
}

#[tauri::command]
fn play(app: AppHandle, path: String) -> Result<(), String> {
    if !is_video(Path::new(&path)) {
        return Err("This is not a video.".into());
    }
    app.opener().open_path(path, None::<&str>).map_err(|e| e.to_string())
}

#[tauri::command]
fn reveal(app: AppHandle, path: String) -> Result<(), String> {
    app.opener().reveal_item_in_dir(path).map_err(|e| e.to_string())
}

#[tauri::command]
fn licence(app: AppHandle) -> Result<(), String> {
    open_page(&app, "https://pypi.org/project/nvidia-vfx/")
}

#[tauri::command]
fn releases(app: AppHandle) -> Result<(), String> {
    open_page(&app, "https://github.com/polednik-xyz/moreframes/releases/latest")
}

fn open_page(app: &AppHandle, url: &str) -> Result<(), String> {
    app.opener().open_url(url, None::<&str>).map_err(|e| e.to_string())
}

fn is_video(path: &Path) -> bool {
    let ending = path.extension().and_then(|e| e.to_str()).unwrap_or_default().to_lowercase();
    VIDEO.contains(&ending.as_str()) && path.is_file()
}

/// Windows 11 22H2 draws the blurred see-through background itself. Older versions make the window lag while moving.
fn has_glass() -> bool {
    windows_version::OsVersion::current().build >= 22621
}

fn main() {
    tauri::Builder::default()
        .plugin(tauri_plugin_dialog::init())
        .plugin(tauri_plugin_opener::init())
        .manage(Engine::default())
        .invoke_handler(tauri::generate_handler![hello, install, cancel_install, call, pick, play, reveal, licence, update::newer_version, releases])
        .setup(|app| {
            if has_glass() {
                let window = app.get_webview_window("main").unwrap();
                window.set_effects(WindowEffectsConfig { effects: vec![Effect::Acrylic], ..Default::default() })?;
            }
            Ok(())
        })
        .build(tauri::generate_context!())
        .expect("the window could not be created")
        .run(|app, event| {
            if let RunEvent::Exit = event {
                setup::cancel();
                app.state::<Engine>().stop();
            }
        });
}
