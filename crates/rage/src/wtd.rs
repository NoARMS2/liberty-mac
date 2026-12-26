//! WTD texture dictionaries: `pgDictionary<grcTexturePC>`.
//! Struct offsets from GTA-Network/IV-Network `IV-RSCEN.txt`, checked against real files.

use anyhow::{Result, bail};

use crate::rsc::Resource;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Format {
    Dxt1,
    Dxt3,
    Dxt5,
    /// D3DFMT_A8R8G8B8 — BGRA bytes in memory.
    Argb8,
    /// D3DFMT_L8 — one grey byte per pixel.
    L8,
}

impl Format {
    fn from_d3d(v: u32) -> Option<Format> {
        Some(match &v.to_le_bytes() {
            b"DXT1" => Format::Dxt1,
            b"DXT3" => Format::Dxt3,
            b"DXT5" => Format::Dxt5,
            _ => match v {
                21 => Format::Argb8,
                50 => Format::L8,
                _ => return None,
            },
        })
    }

    /// Bytes for the top mip level.
    pub fn level0_len(self, w: usize, h: usize) -> usize {
        let blocks = w.div_ceil(4) * h.div_ceil(4);
        match self {
            Format::Dxt1 => blocks * 8,
            Format::Dxt3 | Format::Dxt5 => blocks * 16,
            Format::Argb8 => w * h * 4,
            Format::L8 => w * h,
        }
    }
}

#[derive(Debug, Clone)]
pub struct Texture {
    pub name: String,
    pub width: u16,
    pub height: u16,
    pub format: Format,
    /// Mip levels actually present in `data` (the header count, trimmed if the file is short).
    pub levels: u8,
    /// Every mip level back to back, still compressed (as the GPU wants it).
    pub data: Vec<u8>,
}

impl Texture {
    pub fn level0(&self) -> &[u8] {
        &self.data[..self.format.level0_len(self.width as usize, self.height as usize)]
    }

    /// Does any texel, at any mip level, have an alpha under `floor`? If not, cutting this texture
    /// out at a lower alpha than that can't remove a thing: filtering only mixes texels. Formats
    /// without stored alpha never do.
    pub fn alpha_below(&self, floor: u8) -> bool {
        match self.format {
            Format::Dxt3 => self.data.chunks_exact(16).any(|b| b[..8].iter().any(|x| (x & 15) * 17 < floor || (x >> 4) * 17 < floor)),
            Format::Dxt5 => self.data.chunks_exact(16).any(|b| dxt5_alpha_below(b, floor)),
            Format::Argb8 => self.data.chunks_exact(4).any(|p| p[3] < floor),
            Format::Dxt1 | Format::L8 => false,
        }
    }
}

/// A DXT5 block's alpha: two end values, then a 3-bit index per texel into the steps between them
/// (eight steps, or six plus plain 0 and 255 when the first end isn't the larger).
fn dxt5_alpha_below(b: &[u8], floor: u8) -> bool {
    let (a0, a1) = (b[0] as u32, b[1] as u32);
    if a0 > a1 && a1 >= floor as u32 {
        return false;
    }
    let bits = b[2..8].iter().rev().fold(0u64, |v, &x| v << 8 | x as u64);
    (0..16).any(|t| {
        let k = (bits >> (3 * t) & 7) as u32;
        let a = match k {
            0 => a0,
            1 => a1,
            _ if a0 > a1 => ((8 - k) * a0 + (k - 1) * a1) / 7,
            6 => 0,
            7 => 255,
            _ => ((6 - k) * a0 + (k - 1) * a1) / 5,
        };
        a < floor as u32
    })
}

/// Byte length of mip levels 0..levels.
pub fn mips_len(format: Format, w: usize, h: usize, levels: u8) -> usize {
    (0..levels as u32).map(|i| format.level0_len((w >> i).max(1), (h >> i).max(1))).sum()
}

/// A .wtd file: the dictionary sits at the resource root.
pub fn read(res: &Resource) -> Result<Vec<Texture>> {
    read_at(res, Resource::ROOT)
}

/// A texture dictionary at any pointer (e.g. embedded in a drawable's shader group).
pub fn read_at(res: &Resource, root: u32) -> Result<Vec<Texture>> {
    let hashes = res.u32(root, 0x10)?;
    let list = res.u32(root, 0x18)?;
    let count = res.u16(root, 0x1C)? as usize;
    let mut out = Vec::with_capacity(count);
    for i in 0..count {
        let t = res.u32(list, i * 4)?;
        // Some LOD dictionaries (slod_*) carry no name strings, only the name hashes.
        let name = match res.u32(t, 0x14)? {
            0 => format!("hash_{:08x}", res.u32(hashes, i * 4)?),
            p => crate::drawable::normalise_name(&res.cstr(p)?),
        };
        // Pixel pointer is at +0x48 in type-8 dictionaries but +0x44 in the older type-7 ones
        // (slod_*); take whichever field points into the graphics segment.
        let is_gfx = |p: u32| p >> 28 == 6;
        let pixels = match (res.u32(t, 0x48)?, res.u32(t, 0x44)?) {
            (p, _) if is_gfx(p) => p,
            (_, p) if is_gfx(p) => p,
            _ => continue, // placeholder entry with no pixel data
        };
        let width = res.u16(t, 0x1C)?;
        let height = res.u16(t, 0x1E)?;
        let fmt_raw = res.u32(t, 0x20)?;
        let Some(format) = Format::from_d3d(fmt_raw) else {
            bail!("texture {name}: unknown D3D format {fmt_raw:#X}");
        };
        let (w, h) = (width as usize, height as usize);
        let (seg, off) = res.at(pixels)?;
        let available = seg.len() - off;
        let mut levels = res.u8(t, 0x27)?.max(1);
        while levels > 1 && mips_len(format, w, h, levels) > available {
            levels -= 1;
        }
        let data = res.bytes(pixels, mips_len(format, w, h, levels))?.to_vec();
        out.push(Texture { name, width, height, format, levels, data });
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn dxt5(a0: u8, a1: u8, index: u64) -> Texture {
        let bits = (0..16).fold(0u64, |v, t| v | index << (3 * t));
        let mut data = vec![a0, a1];
        data.extend(&bits.to_le_bytes()[..6]);
        data.extend([0; 8]);
        Texture { name: String::new(), width: 4, height: 4, format: Format::Dxt5, levels: 1, data }
    }

    #[test]
    fn dxt5_alpha() {
        assert!(!dxt5(255, 200, 7).alpha_below(136));
        assert!(!dxt5(255, 0, 0).alpha_below(136), "the low end isn't used");
        assert!(dxt5(255, 0, 1).alpha_below(136));
        assert!(!dxt5(255, 0, 2).alpha_below(136), "218");
        assert!(dxt5(255, 0, 5).alpha_below(136), "109");
        assert!(dxt5(200, 255, 6).alpha_below(136), "index 6 is plain 0");
        assert!(!dxt5(200, 255, 7).alpha_below(136), "index 7 is plain 255");
    }

    #[test]
    fn dxt3_alpha() {
        let mut t = dxt5(0xFF, 0xFF, 7);
        t.format = Format::Dxt3;
        t.data[..8].fill(0xFF);
        assert!(!t.alpha_below(136));
        t.data[3] = 0x7F;
        assert!(t.alpha_below(136));
    }
}
