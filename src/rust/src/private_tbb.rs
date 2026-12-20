//! macOS-only post-link isolation of BridgeStan's TBB libraries.
//! Models keep their original .so untouched; all models using identical TBB bytes
//! point at one shared, content-addressed bundle. Never publish a partial image.
#![cfg(target_os = "macos")]

use sha2::{Digest, Sha256};
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::Mutex;
use std::time::{SystemTime, UNIX_EPOCH};

static PUBLISH: Mutex<()> = Mutex::new(());
const CORE: &str = "libtbb.dylib";
const FORMAT: &[u8] = b"nutpieR-private-tbb-v4\0";

fn run(program: &str, args: &[&std::ffi::OsStr]) -> std::result::Result<String, String> {
    let output = Command::new(program)
        .args(args)
        .output()
        .map_err(|e| format!("{program}: {e}"))?;
    if !output.status.success() {
        return Err(format!(
            "{program} failed: {}",
            String::from_utf8_lossy(&output.stderr).trim()
        ));
    }
    Ok(String::from_utf8_lossy(&output.stdout).into_owned())
}
fn strarg(s: &str) -> &std::ffi::OsStr {
    std::ffi::OsStr::new(s)
}
fn dependencies(path: &Path) -> std::result::Result<Vec<String>, String> {
    let text = run("otool", &[strarg("-L"), path.as_os_str()])?;
    Ok(text
        .lines()
        .skip(1)
        .filter_map(|line| {
            line.trim()
                .split_once(" (compatibility version ")
                .map(|(name, _)| name.to_owned())
        })
        .collect())
}
fn rpaths(path: &Path) -> std::result::Result<Vec<String>, String> {
    let text = run("otool", &[strarg("-l"), path.as_os_str()])?;
    let mut paths = Vec::new();
    let mut rpath = false;
    for line in text.lines() {
        let line = line.trim();
        if line.starts_with("cmd ") {
            rpath = line == "cmd LC_RPATH";
        }
        if rpath && line.starts_with("path ") {
            if let Some((path, _)) = line[5..].rsplit_once(" (offset ") {
                paths.push(path.to_owned());
            }
            rpath = false;
        }
    }
    Ok(paths)
}
fn sign(path: &Path) -> std::result::Result<(), String> {
    run(
        "codesign",
        &[
            strarg("--force"),
            strarg("--sign"),
            strarg("-"),
            path.as_os_str(),
        ],
    )?;
    Ok(())
}
fn change(path: &Path, old: &str, new: &Path) -> std::result::Result<(), String> {
    run(
        "install_name_tool",
        &[
            strarg("-change"),
            strarg(old),
            new.as_os_str(),
            path.as_os_str(),
        ],
    )?;
    Ok(())
}
fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}
fn temp_near(path: &Path) -> PathBuf {
    let n = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_nanos();
    path.with_file_name(format!(
        ".nutpieR-{}-{n}-{}",
        std::process::id(),
        path.file_name().unwrap_or_default().to_string_lossy()
    ))
}
fn ensure_adjacent_link(link: &Path, target: &Path) -> std::result::Result<(), String> {
    use std::os::unix::fs::symlink;
    let canonical_target =
        fs::canonicalize(target).map_err(|e| format!("{}: {e}", target.display()))?;
    let validate_existing = || {
        match fs::canonicalize(link) {
        Ok(existing) if existing == canonical_target => Ok(()),
        _ => Err(format!(
            "private TBB link {} already exists but does not point to {}; remove it after other jobs finish",
            link.display(),
            canonical_target.display()
        )),
    }
    };
    match fs::symlink_metadata(link) {
        Ok(_) => return validate_existing(),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => (),
        Err(e) => return Err(format!("{}: {e}", link.display())),
    }
    // symlink() creates the complete link atomically and refuses to overwrite
    // even a broken link published by another process. No rename-overwrite race.
    match symlink(&canonical_target, link) {
        Ok(()) => validate_existing(),
        Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => validate_existing(),
        Err(e) => Err(format!("{}: {e}", link.display())),
    }
}

fn check_dependencies(deps: &[String]) -> Result<(), String> {
    for dep in deps {
        let name = dep.rsplit('/').next().unwrap_or(dep);
        if (name.starts_with("libtbb") && name != CORE)
            || (name.starts_with("n_p") || name.starts_with("n_m")) && name.ends_with(".dylib")
        {
            return Err(format!("unsupported Stan TBB dependency {dep}; recompile the original Stan source with nutpie_compile_model() before sampling"));
        }
    }
    Ok(())
}

pub(crate) fn package(model: &Path) -> std::result::Result<PathBuf, String> {
    let _guard = PUBLISH
        .lock()
        .map_err(|_| "private TBB packaging lock poisoned".to_string())?;
    if !model.is_file() {
        return Err(format!("model library not found: {}", model.display()));
    }
    let deps = dependencies(model)?;
    check_dependencies(&deps)?;
    // Never reinterpret an already-private artifact as source (its dependency
    // paths and possibly its original Stan rpath are no longer authoritative).
    if model
        .file_stem()
        .and_then(|n| n.to_str())
        .is_some_and(|s| s.contains("_nutpieR_private_"))
    {
        if deps.iter().any(|d| d.ends_with(CORE)) {
            return Err(format!(
                "private TBB model still has public dependencies: {}; recompile the model",
                model.display()
            ));
        }
        let private_deps: Vec<_> = deps
            .iter()
            .filter_map(|dep| dep.strip_prefix("@rpath/n_"))
            .filter(|suffix| suffix.ends_with(".dylib") && suffix.starts_with('t'))
            .collect();
        if !private_deps.is_empty() {
            // v2 artifacts carry the absolute shared-bundle rpath; v3 keeps
            // short @loader_path and symlinks to the shared bundle beside the model.
            let base = rpaths(model)?
                .into_iter()
                .find(|p| p == "@loader_path" || p.contains("/nutpieR/tbb/"))
                .ok_or("private TBB model missing private rpath; recompile the model")?;
            let directory = if base == "@loader_path" {
                model
                    .parent()
                    .ok_or("private TBB model has no parent directory")?
            } else {
                Path::new(&base)
            };
            for suffix in private_deps {
                let file = directory.join(format!("n_{suffix}"));
                if !file.is_file() {
                    // A cache cleaner may remove the shared bundle while a
                    // serialized model path survives. Recreate it from the raw
                    // sibling rather than leaving a permanent broken cache hit.
                    if let Some((stem, _)) = model
                        .file_stem()
                        .and_then(|s| s.to_str())
                        .and_then(|s| s.rsplit_once("_nutpieR_private_"))
                    {
                        let raw = model.with_file_name(format!("{stem}.so"));
                        if raw.is_file() {
                            drop(_guard);
                            return package(&raw);
                        }
                    }
                    return Err(format!(
                        "private TBB bundle was removed ({}); recompile with cache = FALSE or run nutpie_clear_cache() first",
                        file.display()
                    ));
                }
            }
        }
        return Ok(model.to_path_buf());
    }
    let Some(dep) = deps.iter().find(|d| d.ends_with("/libtbb.dylib")) else {
        return Ok(model.to_path_buf());
    };
    let model_dir = model
        .parent()
        .ok_or("model library has no parent directory")?;
    // Resolve the original rpath, not the current BridgeStan installation.
    let (old_rpath, src) = rpaths(model)?
        .into_iter()
        .find_map(|base| {
            let expanded = base.replace("@loader_path", &model_dir.to_string_lossy());
            let path = Path::new(&expanded).join(CORE);
            path.is_file().then_some((base, path))
        })
        .ok_or_else(|| {
            format!(
                "cannot find {CORE} in model rpaths ({}); recompile the model",
                model.display()
            )
        })?;
    check_dependencies(&dependencies(&src)?)?;
    let bytes = fs::read(&src).map_err(|e| format!("{}: {e}", src.display()))?;
    let mut hash = Sha256::new();
    hash.update(FORMAT);
    hash.update(&bytes);
    let version = hex(&hash.finalize())[..24].to_string();
    let private_file = format!("n_t{}.dylib", &version[..16]);
    let id = format!("@rpath/{private_file}");
    let home = dirs::home_dir().ok_or("cannot locate home directory for private TBB bundle")?;
    let root = home.join(".cache/nutpieR/tbb");
    let bundle = root.join(&version);
    fs::create_dir_all(&root).map_err(|e| format!("{}: {e}", root.display()))?;
    if !bundle.is_dir() {
        let staging = temp_near(&bundle);
        let result = (|| {
            fs::create_dir(&staging).map_err(|e| e.to_string())?;
            let file = staging.join(&private_file);
            fs::write(&file, &bytes).map_err(|e| e.to_string())?;
            fs::set_permissions(
                &file,
                fs::metadata(&src).map_err(|e| e.to_string())?.permissions(),
            )
            .map_err(|e| e.to_string())?;
            run(
                "install_name_tool",
                &[strarg("-id"), strarg(&id), file.as_os_str()],
            )?;
            sign(&file)?;
            Ok::<_, String>(())
        })();
        if let Err(e) = result {
            let _ = fs::remove_dir_all(&staging);
            return Err(e);
        }
        if let Err(e) = fs::rename(&staging, &bundle) {
            // A different process may have published the same content first.
            let _ = fs::remove_dir_all(&staging);
            if !bundle.is_dir() {
                return Err(format!("publish {}: {e}", bundle.display()));
            }
        }
    }
    let target = bundle.join(&private_file);
    if !target.is_file() {
        return Err(format!(
                "incomplete private TBB bundle: {}; remove this bundle directory after other jobs finish, then retry",
                bundle.display()
            ));
    }
    // Keep the model's rpath short regardless of the user's HOME length.
    // The versioned install IDs and shared target still deduplicate TBB.
    ensure_adjacent_link(&model_dir.join(private_file), &target)?;
    let model_bytes = fs::read(model).map_err(|e| e.to_string())?;
    let mut model_hash = Sha256::new();
    model_hash.update(FORMAT);
    model_hash.update(&model_bytes);
    model_hash.update(bundle.as_os_str().as_encoded_bytes());
    let model_version = hex(&model_hash.finalize())[..16].to_owned();
    let stem = model.file_stem().unwrap().to_string_lossy();
    let derived = model.with_file_name(format!("{stem}_nutpieR_private_{model_version}.so"));
    if !derived.exists() {
        let staging = temp_near(&derived);
        let result = (|| {
            fs::write(&staging, &model_bytes).map_err(|e| e.to_string())?;
            fs::set_permissions(
                &staging,
                fs::metadata(model)
                    .map_err(|e| e.to_string())?
                    .permissions(),
            )
            .map_err(|e| e.to_string())?;
            // Drop the original Stan rpath so public TBB is never in dyld's
            // search path. Replacing (rather than adding) also frees Mach-O
            // header space for renamed dependency load commands.
            run(
                "install_name_tool",
                &[
                    strarg("-rpath"),
                    strarg(&old_rpath),
                    strarg("@loader_path"),
                    staging.as_os_str(),
                ],
            )?;
            change(&staging, dep, Path::new(&id))?;
            // Distinguish the derived image from its still-valid raw sibling.
            // Changing a long original absolute ID to a short private ID also
            // frees header space on model builds without -headerpad.
            if let Some(id) = dependencies(&staging)?.first() {
                if id == &model.to_string_lossy() {
                    let new_id = format!("@rpath/n_model_{model_version}.so");
                    run(
                        "install_name_tool",
                        &[strarg("-id"), strarg(&new_id), staging.as_os_str()],
                    )?;
                }
            }
            sign(&staging)?;
            Ok::<_, String>(())
        })();
        if let Err(e) = result {
            let _ = fs::remove_file(&staging);
            return Err(e);
        }
        if let Err(e) = fs::rename(&staging, &derived) {
            let _ = fs::remove_file(&staging);
            if !derived.is_file() {
                return Err(format!("publish {}: {e}", derived.display()));
            }
        }
    }
    Ok(derived)
}
