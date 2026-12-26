//! Asks GitHub whether a newer release is out. Nothing is downloaded or installed.
use serde_json::Value;
use std::time::Duration;

const LATEST: &str = "https://api.github.com/repos/polednik-xyz/moreframes/releases/latest";

/// The newer version, if there is one. Being offline is normal, so every failure is a silent None.
#[tauri::command(async)]
pub fn newer_version() -> Option<String> {
    let agent: ureq::Agent = ureq::Agent::config_builder()
        .timeout_global(Some(Duration::from_secs(10)))
        .https_only(true)
        .build()
        .into();
    let mut response = agent.get(LATEST).header("User-Agent", "MoreFrames").call().ok()?;
    let body = response.body_mut().with_config().limit(1 << 20).read_to_vec().ok()?;
    let release: Value = serde_json::from_slice(&body).ok()?;
    newer(release["tag_name"].as_str()?, env!("CARGO_PKG_VERSION"))
}

/// The tag's version, written again from its numbers, if it is higher than the running one.
fn newer(tag: &str, running: &str) -> Option<String> {
    let found = numbers(tag.strip_prefix('v')?)?;
    (found > numbers(running)?).then(|| found.map(|n| n.to_string()).join("."))
}

/// "2.0.1" as [2, 0, 1]. Three whole numbers and nothing else.
fn numbers(version: &str) -> Option<[u32; 3]> {
    let mut parts = version.split('.').map(|p| p.bytes().all(|b| b.is_ascii_digit()).then(|| p.parse().ok()).flatten());
    let numbers = [parts.next()??, parts.next()??, parts.next()??];
    parts.next().is_none().then_some(numbers)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn higher_versions_are_newer() {
        for tag in ["v2.0.2", "v2.1.0", "v3.0.0"] {
            assert_eq!(newer(tag, "2.0.1").as_deref(), Some(&tag[1..]));
        }
        assert_eq!(newer("v2.10.0", "2.9.0").as_deref(), Some("2.10.0"));
    }

    #[test]
    fn equal_and_older_versions_are_not() {
        for tag in ["v2.0.1", "v2.0.0", "v1.9.9"] {
            assert_eq!(newer(tag, "2.0.1"), None, "{tag}");
        }
        assert_eq!(newer("v2.9.0", "2.10.0"), None);
    }

    #[test]
    fn anything_else_is_ignored() {
        for tag in ["", "v", "3.0.0", "v3", "v3.0", "v3.0.0.0", "v3..0", "v+3.0.0", "v3.0.x", "v3.0.0-beta", " v3.0.0", "vv3.0.0", "v99999999999.0.0", "latest"] {
            assert_eq!(newer(tag, "2.0.1"), None, "{tag}");
        }
    }
}
