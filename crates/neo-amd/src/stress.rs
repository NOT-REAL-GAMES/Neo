//! Host-side buffers for the stress-quads examples, in neo-runtime's packed format
//! (resource_packing.rs), and the camera live-window computes. neo-runtime itself does not
//! build on Linux, so the layout is reproduced here: mesh header 48 bytes, instance header
//! 40 bytes, 16-byte attribute records, data at the next 16-byte boundary.

pub struct Grid {
    pub x: u32,
    pub y: u32,
    pub z: u32,
}

fn put(b: &mut [u8], at: usize, v: u32) {
    b[at..at + 4].copy_from_slice(&v.to_le_bytes());
}

/// A one-quad triangle-list mesh (position f32x3); the instance kernels only read its header.
pub fn demo_mesh() -> Vec<u8> {
    let verts: [[f32; 3]; 4] = [[-1.0, -1.0, 0.0], [1.0, -1.0, 0.0], [1.0, 1.0, 0.0], [-1.0, 1.0, 0.0]];
    let idx: [u32; 6] = [0, 1, 2, 0, 2, 3];
    let (attr_off, vtx_off) = (48usize, 64usize);
    let idx_off = vtx_off + 48;
    let mut b = vec![0u8; idx_off + 24];
    let header = [0x4d48_454e, 1, 48, 4, 12, vtx_off as u32, 6, 2, idx_off as u32, 1, attr_off as u32, 1];
    for (i, v) in header.into_iter().enumerate() {
        put(&mut b, i * 4, v);
    }
    put(&mut b, attr_off, 1); // position
    put(&mut b, attr_off + 4, 2); // f32x3
    for (i, v) in verts.iter().flatten().enumerate() {
        put(&mut b, vtx_off + i * 4, v.to_bits());
    }
    for (i, v) in idx.iter().enumerate() {
        put(&mut b, idx_off + i * 4, *v);
    }
    b
}

fn quat_from_euler(pitch: f32, yaw: f32, roll: f32) -> [f32; 4] {
    let (sx, cx) = (pitch * 0.5).sin_cos();
    let (sy, cy) = (yaw * 0.5).sin_cos();
    let (sz, cz) = (roll * 0.5).sin_cos();
    [
        sx * cy * cz + cx * sy * sz,
        cx * sy * cz - sx * cy * sz,
        cx * cy * sz + sx * sy * cz,
        cx * cy * cz - sx * sy * sz,
    ]
}

/// `stress_instances` repacked AoSoA with `group` lanes per group: each attribute is a stream
/// (4-aligned, one after another) of groups of `group` elements.
pub fn stress_instances_aosoa(g: &Grid, group: u32) -> Vec<u8> {
    let aos = stress_instances(g);
    let count = (g.x * g.y * g.z) as usize;
    let gs = group as usize;
    let padded = count.div_ceil(gs) * gs;
    let fields = [(1u32, 2u32, 0usize, 12usize), (2, 3, 12, 16), (3, 1, 28, 8), (4, 4, 36, 4)];
    let (attr_off, data_off) = (40usize, 112usize);
    let mut streams = Vec::new();
    let mut cursor = 0usize;
    for f in &fields {
        cursor = cursor.next_multiple_of(4);
        streams.push(cursor);
        cursor += padded * f.3;
    }
    let mut b = vec![0u8; data_off + cursor];
    let header = [0x4948_454e, 2, 40, count as u32, 40, data_off as u32, 4, attr_off as u32, 2, group];
    for (i, v) in header.into_iter().enumerate() {
        put(&mut b, i * 4, v);
    }
    for (i, (sem, fmt, off, _)) in fields.iter().enumerate() {
        let a = attr_off + i * 16;
        put(&mut b, a, *sem);
        put(&mut b, a + 4, *fmt);
        put(&mut b, a + 8, streams[i] as u32);
        put(&mut b, a + 12, *off as u32);
    }
    // The AoS blob's data also starts at byte 112.
    for (i, (_, _, off, size)) in fields.iter().enumerate() {
        for e in 0..count {
            let src = 112 + e * 40 + off;
            let dst = data_off + streams[i] + (e / gs) * gs * size + (e % gs) * size;
            b[dst..dst + size].copy_from_slice(&aos[src..src + size]);
        }
    }
    b
}

/// live-window's `create_stress_instances`, packed AoS: position f32x3 @0, rotation f32x4 @12,
/// scale f32x2 @28, color u8x4 @36, stride 40.
pub fn stress_instances(g: &Grid) -> Vec<u8> {
    let count = (g.x * g.y * g.z) as usize;
    let (attr_off, data_off) = (40usize, 112usize); // 40 + 4*16 = 104, aligned to 16
    let mut b = vec![0u8; data_off + count * 40];
    let header = [0x4948_454e, 2, 40, count as u32, 40, data_off as u32, 4, attr_off as u32, 0, 1];
    for (i, v) in header.into_iter().enumerate() {
        put(&mut b, i * 4, v);
    }
    for (i, (sem, fmt, off)) in [(1, 2, 0), (2, 3, 12), (3, 1, 28), (4, 4, 36)].into_iter().enumerate() {
        let a = attr_off + i * 16;
        put(&mut b, a, sem);
        put(&mut b, a + 4, fmt);
        put(&mut b, a + 8, off);
        put(&mut b, a + 12, off);
    }
    let spacing = 0.085f32;
    let (ox, oy, oz) = ((g.x as f32 - 1.0) * 0.5, (g.y as f32 - 1.0) * 0.5, (g.z as f32 - 1.0) * 0.5);
    let mut at = data_off;
    for z in 0..g.z {
        for y in 0..g.y {
            for x in 0..g.x {
                let id = z * g.x * g.y + y * g.x + x;
                let pos = [(x as f32 - ox) * spacing, (y as f32 - oy) * spacing, (z as f32 - oz) * spacing];
                let yaw = (x as f32 * 0.17 + z as f32 * 0.11).sin() * 0.45;
                let pitch = (y as f32 * 0.13 + z as f32 * 0.07).cos() * 0.35;
                let rot = quat_from_euler(pitch, yaw, 0.0);
                let hash = id.wrapping_mul(747_796_405).wrapping_add(0x9e37_79b9);
                let (r, gg, bb) = ((hash >> 16) & 255, (hash >> 8) & 255, hash & 255);
                let mut f = Vec::with_capacity(10);
                f.extend(pos.map(f32::to_bits));
                f.extend(rot.map(f32::to_bits));
                f.extend([spacing * 0.32, spacing * 0.32].map(f32::to_bits));
                f.push(bb | (gg << 8) | (r << 16) | 0xff00_0000);
                for (k, v) in f.into_iter().enumerate() {
                    put(&mut b, at + k * 4, v);
                }
                at += 40;
            }
        }
    }
    b
}

fn cross(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
}

fn normalize(v: [f32; 3]) -> [f32; 3] {
    let len = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
    if len > 0.0 { [v[0] / len, v[1] / len, v[2] / len] } else { [1.0, 0.0, 0.0] }
}

/// live-window's auto-orbit `CameraParams` at `time` (origin, right, up, forward, grid, view,
/// config; 7 x 16 bytes).
pub fn camera(w: u32, h: u32, time: f32, g: &Grid) -> Vec<u8> {
    let aspect = w as f32 / h as f32;
    let tan_y = (60.0f32.to_radians() * 0.5).tan();
    let tan_x = tan_y * aspect;
    let (radius, angle) = (14.5f32, time * 0.23);
    let origin = [angle.cos() * radius, angle.sin() * radius, 5.3];
    let forward = normalize([-origin[0], -origin[1], -origin[2] * 0.72]);
    let right = normalize(cross(forward, [0.0, 0.0, 1.0]));
    let up = normalize(cross(right, forward));
    let f4 = |v: [f32; 3]| [v[0].to_bits(), v[1].to_bits(), v[2].to_bits(), 0];
    let mut words = Vec::new();
    words.extend(f4(origin));
    words.extend(f4(right));
    words.extend(f4(up));
    words.extend(f4(forward));
    words.extend([g.x, g.y, g.z, g.x * g.y * g.z]);
    words.extend([tan_x, tan_y, 0.085, 2.0 / w.min(h).max(1) as f32].map(f32::to_bits));
    words.extend([0, 32, 0, 0]);
    words.iter().flat_map(|w| w.to_le_bytes()).collect()
}

pub fn words(b: &[u8]) -> Vec<u32> {
    b.chunks(4)
        .map(|c| {
            let mut w = [0u8; 4];
            w[..c.len()].copy_from_slice(c);
            u32::from_le_bytes(w)
        })
        .collect()
}
