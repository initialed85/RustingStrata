//! Records the git commit the binary is built from as `STRATA_GIT_COMMIT` (with `-dirty` when the tree has local
//! changes), for the state files' header (`gpu_model::state_file`): a state written by one build is refused by another.
//! Outside a git checkout (a crates.io build) it is `unknown`.
use std::process::Command;

fn main() {
    let git = |args: &[&str]| Command::new("git").args(args).output().ok().filter(|o| o.status.success())
        .map(|o| String::from_utf8_lossy(&o.stdout).trim().to_string());
    let commit = match git(&["rev-parse", "--short=10", "HEAD"]) {
        Some(c) => {
            let dirty = git(&["status", "--porcelain", "--untracked-files=no"]).is_some_and(|s| !s.is_empty());
            if dirty { format!("{c}-dirty") } else { c }
        }
        None => "unknown".into(),
    };
    println!("cargo:rustc-env=STRATA_GIT_COMMIT={commit}");
    // A commit or a change to a tracked file changes the answer.
    for p in [".git/HEAD", ".git/index", "src"] { println!("cargo:rerun-if-changed={p}"); }
    if let Some(r) = git(&["symbolic-ref", "-q", "HEAD"]) { println!("cargo:rerun-if-changed=.git/{r}"); }
}
