//! AMD-native resource selection for PS1E5E.

use crate::{
    image_run::pack_named,
    kernel::{Gpu, Kernel},
};
use amd_direct::guest_world_mrt::{
    Ps1e5eArraySelection, Ps1e5eGpuSelection, Ps1e5eLookup, Ps1e5eTextureControls,
    Ps1e5eTextureSelection,
};
use std::sync::OnceLock;

const SOURCE: &str = include_str!("world_1e5e.neo");

fn compile(name: &str) -> Result<Kernel, String> {
    let program = neo_lang::parse(SOURCE).map_err(|error| error.to_string())?;
    let entry = program
        .kernels
        .iter()
        .find(|kernel| kernel.name == name)
        .ok_or_else(|| format!("missing PS1E5E selector kernel {name}"))?;
    let ir = neo_lang::ir::lower_kernel(SOURCE, entry).map_err(|error| error.to_string())?;
    crate::isel::compile(&ir)
}

pub struct Selection<'a> {
    gpu: &'a Gpu,
}

impl<'a> Selection<'a> {
    pub fn new(gpu: &'a Gpu) -> Self {
        Self { gpu }
    }
}

impl Ps1e5eGpuSelection for Selection<'_> {
    fn lookup(&mut self, role: Ps1e5eLookup, word: u32, bound: u32) -> Result<u32, String> {
        static KERNEL: OnceLock<Result<Kernel, String>> = OnceLock::new();
        let kernel = KERNEL
            .get_or_init(|| compile("world_1e5e_lookup"))
            .as_ref()
            .map_err(Clone::clone)?;
        let mut result = self.gpu.alloc(8)?;
        result.dwords()[..2].fill(u32::MAX);
        let args = pack_named(
            kernel,
            &[("result", result.va)],
            &[("role", role as u32), ("word", word), ("bound", bound)],
        )?;
        self.gpu
            .launch(kernel, &args, [1, 1, 1], [1, 1, 1], &[&result])?;
        match result.dwords()[..2] {
            [0, offset] if offset < bound => Ok(offset),
            _ => Err(format!("PS1E5E Radeon {role:?} row exceeds its checked V#")),
        }
    }

    fn textures(
        &mut self,
        material: &[u8; 0x1c],
        tint: &[u8; 0x18],
        controls: Ps1e5eTextureControls,
        texture_count: u32,
    ) -> Result<Ps1e5eTextureSelection, String> {
        static KERNEL: OnceLock<Result<Kernel, String>> = OnceLock::new();
        let kernel = KERNEL
            .get_or_init(|| compile("world_1e5e_textures"))
            .as_ref()
            .map_err(Clone::clone)?;
        let mut snapshot = self.gpu.alloc((material.len() + tint.len()) as u64)?;
        snapshot.write(0, material);
        snapshot.write(material.len(), tint);
        let mut result = self.gpu.alloc(12 * 4)?;
        result.dwords()[..12].fill(u32::MAX);
        let args = pack_named(
            kernel,
            &[("snapshot", snapshot.va), ("result", result.va)],
            &[
                ("scale_x", controls.scales[0]),
                ("scale_y", controls.scales[1]),
                ("direct_layer", controls.direct_layer),
                ("gradient", controls.gradient),
                ("packed0", controls.packed_layers[0]),
                ("packed1", controls.packed_layers[1]),
                ("packed2", controls.packed_layers[2]),
                ("shadow", controls.shadow),
                ("texture_count", texture_count),
            ],
        )?;
        self.gpu
            .launch(kernel, &args, [1, 1, 1], [1, 1, 1], &[&snapshot, &result])?;
        let [
            status,
            color,
            normal,
            properties,
            contrast,
            auxiliary,
            mask,
            tint,
            array,
            last_layer,
            gradient,
            shadow,
        ] = result.dwords()[..12].try_into().unwrap();
        match status {
            0 => {}
            1 => return Err("PS1E5E GPU found unsupported floating-point texture controls".into()),
            2 => return Err("PS1E5E GPU texture index exceeds its checked T#".into()),
            3 => return Err("PS1E5E GPU direct layer exceeds the packed layer domain".into()),
            _ => return Err("native AMD did not prove PS1E5E texture slots".into()),
        }
        let material = [color, normal, properties, contrast, auxiliary];
        let valid = |slot| (1..texture_count).contains(&slot);
        if !material.into_iter().all(valid) || shadow > 1 || gradient > 1 {
            return Err("PS1E5E GPU returned an invalid texture selection".into());
        }
        let tint = match [mask, tint] {
            [0, 0] => None,
            [mask, tint] if valid(mask) && valid(tint) => Some([mask, tint]),
            _ => return Err("PS1E5E GPU returned an invalid tint selection".into()),
        };
        let array = match (array, last_layer, gradient) {
            (0, 0, 0) => None,
            (slot, 0..=63, gradient) if valid(slot) => Some(Ps1e5eArraySelection {
                slot,
                last_layer,
                gradient: gradient == 1,
            }),
            _ => return Err("PS1E5E GPU returned an invalid array selection".into()),
        };
        Ok(Ps1e5eTextureSelection {
            material,
            tint,
            array,
            shadow_e70: shadow == 1,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn compiles_1e5e_selectors() {
        for name in ["world_1e5e_lookup", "world_1e5e_textures"] {
            compile(name).expect(name);
        }
    }

    #[test]
    #[ignore = "requires exclusive Radeon compute access"]
    fn checks_controlled_ps1e5e_lookup_and_branch_boundaries() -> Result<(), String> {
        let gpu = Gpu::open_igpu()?;
        let mut select = Selection::new(&gpu);
        assert_eq!(select.lookup(Ps1e5eLookup::Entity, 1, 96)?, 48);
        assert_eq!(select.lookup(Ps1e5eLookup::Tint, 0x0001_ffff, 48)?, 24);
        assert!(select.lookup(Ps1e5eLookup::Entity, 1, 95).is_err());
        assert!(select.lookup(Ps1e5eLookup::Tint, 0x0002_ffff, 48).is_err());

        let words = |values: &[u32]| -> Vec<u8> {
            values.iter().flat_map(|word| word.to_le_bytes()).collect()
        };
        let material = words(&[1, 2, 0, 3, 4, 5, 6]).try_into().unwrap();
        let mut tint: [u8; 0x18] = words(&[0, 0, 0, u32::MAX, 7, 8]).try_into().unwrap();
        let mut controls = Ps1e5eTextureControls {
            scales: [24.0f32.to_bits(); 2],
            direct_layer: f32::NAN.to_bits(),
            gradient: f32::NAN.to_bits(),
            packed_layers: [u32::MAX; 3],
            shadow: 3,
        };
        let disabled = select.textures(&material, &tint, controls, 9)?;
        assert_eq!(disabled.material, [1, 2, 4, 5, 6]);
        assert!(disabled.tint.is_none() && disabled.array.is_none() && disabled.shadow_e70);

        tint[0xc..0x10].fill(0);
        controls.scales = [10.0f32.to_bits(); 2];
        controls.direct_layer = 3.75f32.to_bits();
        controls.gradient = 0;
        controls.shadow = 2;
        let direct = select.textures(&material, &tint, controls, 9)?;
        assert_eq!(direct.tint, Some([8, 7]));
        assert!(!direct.shadow_e70);
        let array = direct.array.unwrap();
        assert_eq!(
            (array.slot, array.last_layer, array.gradient),
            (3, 3, false)
        );

        controls.direct_layer = (-1.0f32).to_bits();
        controls.gradient = 1.0f32.to_bits();
        controls.packed_layers = [2 << 30, 3 << 30, 1 << 30];
        let packed = select
            .textures(&material, &tint, controls, 9)?
            .array
            .unwrap();
        assert_eq!(
            (packed.slot, packed.last_layer, packed.gradient),
            (3, 30, true)
        );
        assert!(select.textures(&material, &tint, controls, 8).is_err());
        controls.direct_layer = 64.0f32.to_bits();
        assert!(select.textures(&material, &tint, controls, 9).is_err());
        Ok(())
    }
}
