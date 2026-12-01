//! Lists the GFX10 instructions in neo-amd's output that amd-direct's RDNA 4 lowering refuses,
//! with LLVM's name for each, grouped. Usage: gfx12_todo <file.neo>...
use amd_direct::isa::{decode_one, rdna4};
use std::collections::BTreeMap;

fn main() {
    let mut todo: BTreeMap<String, (String, usize)> = BTreeMap::new();
    for path in std::env::args().skip(1) {
        let src = std::fs::read_to_string(&path).unwrap();
        let prog = neo_lang::parse(&src).unwrap();
        for kd in &prog.kernels {
            let Ok(f) = neo_lang::ir::lower_kernel(&src, kd) else { continue };
            let Ok(k) = neo_amd::isel::compile(&f) else { continue };
            let cx = rdna4::Cx { tmp: 200 };
            let mut i = 0;
            while i < k.code.len() {
                let inst = decode_one(&k.code, i).unwrap();
                let n = inst.len_dwords();
                if let Err(why) = rdna4::lower_inst(&inst, &cx) {
                    let text = neo_amd::llvm::disassemble(&k.code[i..i + n], "gfx1036").unwrap().join(" ");
                    let key = text.split_whitespace().next().unwrap_or("?").to_string();
                    let e = todo.entry(format!("{key}: {why}")).or_insert((text, 0));
                    e.1 += 1;
                }
                i += n;
            }
        }
    }
    for (k, (ex, n)) in todo {
        println!("{n:>5}  {k}    e.g. {ex}");
    }
}
