//! Runs worker.py and passes requests to it, one line of JSON each way.
use crate::setup;
use serde_json::{json, Value};
use std::collections::HashMap;
use std::fs::File;
use std::io::{BufRead, BufReader, Write};
use std::os::windows::process::CommandExt;
use std::path::Path;
use std::process::{Child, ChildStdin, Command, Stdio};
use std::sync::mpsc::{channel, Sender};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::{Duration, Instant};

type Waiting = Arc<Mutex<HashMap<u64, Sender<Value>>>>;

struct Worker {
    child: Child,
    input: ChildStdin,
    waiting: Waiting,
    next: u64,
}

#[derive(Default)]
pub struct Engine(Mutex<Option<Worker>>);

impl Engine {
    pub fn call(&self, scripts: &Path, method: &str, args: Value) -> Result<Value, String> {
        let (send, receive) = channel();
        {
            let mut slot = self.0.lock().unwrap();
            if slot.as_mut().is_some_and(|w| !matches!(w.child.try_wait(), Ok(None))) {
                *slot = None; // it crashed, so start again
            }
            if slot.is_none() {
                *slot = Some(start(scripts).map_err(|e| format!("The video engine did not start: {e}"))?);
            }
            let worker = slot.as_mut().unwrap();
            worker.next += 1;
            let line = json!({ "id": worker.next, "method": method, "args": args }).to_string() + "\n";
            worker.waiting.lock().unwrap().insert(worker.next, send);
            worker.input.write_all(line.as_bytes()).map_err(|e| format!("The video engine stopped: {e}"))?;
        }
        let mut reply = receive.recv().map_err(|_| {
            format!("The video engine stopped unexpectedly. Details are in {}. That file can contain names of your files.", setup::home().join("worker.log").display())
        })?;
        match reply.get("error").and_then(Value::as_str) {
            Some(error) => Err(error.to_string()),
            None => Ok(reply["result"].take()),
        }
    }

    /// Closing the input ends the worker, which first cancels a running conversion and removes its unfinished file.
    pub fn stop(&self) {
        if let Some(Worker { mut child, input, .. }) = self.0.lock().unwrap().take() {
            drop(input);
            let start = Instant::now();
            while matches!(child.try_wait(), Ok(None)) {
                if start.elapsed() > Duration::from_secs(12) {
                    let _ = child.kill();
                    break;
                }
                thread::sleep(Duration::from_millis(30));
            }
        }
    }
}

fn start(scripts: &Path) -> std::io::Result<Worker> {
    let (home, python) = (setup::home(), setup::python());
    std::fs::create_dir_all(&home)?;
    let path = std::env::var("PATH").unwrap_or_default();
    let mut child = Command::new(python)
        .arg(scripts.join("worker.py"))
        .env("PATH", format!("{};{path}", home.join("bin").display()))
        .env("MOREFRAMES_HOME", &home)
        .env("PYTHONNOUSERSITE", "1")
        .env("PYTHONDONTWRITEBYTECODE", "1")
        .env("PYTHONUTF8", "1")
        .env_remove("PYTHONPATH")
        .env_remove("PYTHONHOME")
        .current_dir(&home)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(File::create(home.join("worker.log"))?)
        .creation_flags(setup::NO_WINDOW)
        .spawn()?;
    let (input, output) = (child.stdin.take().unwrap(), child.stdout.take().unwrap());
    let waiting = Waiting::default();
    let answers = waiting.clone();
    thread::spawn(move || {
        for line in BufReader::new(output).lines().map_while(Result::ok) {
            let Ok(reply) = serde_json::from_str::<Value>(&line) else { continue };
            let id = reply["id"].as_u64().unwrap_or_default();
            if let Some(send) = answers.lock().unwrap().remove(&id) {
                let _ = send.send(reply);
            }
        }
        answers.lock().unwrap().clear(); // dropping the senders tells everyone who still waits
    });
    Ok(Worker { child, input, waiting, next: 0 })
}
