//! LLVM 21 as the oracle: disassemble neo's GFX10-form code to check every encoding.

use std::io::Write;
use std::process::{Command, Stdio};

pub const LLVM_MC: &str = "/usr/bin/llvm-mc-21";

/// Disassembles GFX10 dwords for `mcpu` (wave32), one instruction per line, comments stripped.
pub fn disassemble(words: &[u32], mcpu: &str) -> Result<Vec<String>, String> {
    let mut text = String::new();
    for w in words {
        for b in w.to_le_bytes() {
            text.push_str(&format!("0x{b:02x} "));
        }
    }
    let mut child = Command::new(LLVM_MC)
        .args([
            "--disassemble",
            "-arch=amdgcn",
            &format!("-mcpu={mcpu}"),
            "-mattr=+wavefrontsize32",
        ])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .map_err(|e| format!("{LLVM_MC}: {e}"))?;
    child
        .stdin
        .take()
        .unwrap()
        .write_all(text.as_bytes())
        .map_err(|e| e.to_string())?;
    let out = child.wait_with_output().map_err(|e| e.to_string())?;
    let stderr = String::from_utf8_lossy(&out.stderr);
    if stderr.contains("invalid instruction encoding") {
        return Err(format!("LLVM rejects the encoding:\n{stderr}"));
    }
    Ok(String::from_utf8_lossy(&out.stdout)
        .lines()
        .map(|l| l.split("//").next().unwrap().trim().to_string())
        .filter(|l| !l.is_empty() && !l.starts_with('.'))
        .collect())
}
