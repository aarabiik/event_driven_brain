use std::collections::HashMap;
use std::fs::File;
use std::io::{Read, Write};

use crate::core::graph::BrainGraph;

pub const EBG_MAGIC: [u8; 4] = *b"EBG2";
pub const EBG_VERSION: u32 = 2;
pub const OVERLAY_QUANT_SCALE: f32 = 1.0 / 256.0;

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct EbgHeader {
    pub magic: [u8; 4],
    pub version: u32,
    pub num_neurons: u32,
    pub num_edges: u32,
    pub crc32: u32,
}

#[derive(Debug, Clone)]
pub struct CsrGraph {
    pub num_neurons: usize,
    pub row_ptr: Vec<u32>,
    pub col_idx: Vec<u32>,
    pub base_weights: Vec<i8>,
    pub row_scale: Vec<f32>,
    pub overlay_delta: Vec<i16>,
    pub extra_edges: HashMap<u32, Vec<(u32, i16)>>,
    pub fatigue: Vec<f32>,
}

impl CsrGraph {
    pub fn empty(num_neurons: usize) -> Self {
        Self {
            num_neurons,
            row_ptr: vec![0; num_neurons + 1],
            col_idx: Vec::new(),
            base_weights: Vec::new(),
            row_scale: vec![1.0 / 127.0; num_neurons],
            overlay_delta: Vec::new(),
            extra_edges: HashMap::new(),
            fatigue: vec![0.0; num_neurons],
        }
    }

    /// Конвертирует существующий BrainGraph (формата v1) в CSR-представление v2.
    pub fn from_brain_graph(graph: &BrainGraph) -> Self {
        let num_neurons = graph.nodes.len();
        let mut adj: Vec<Vec<(u32, f32)>> = vec![Vec::new(); num_neurons];

        for syn in &graph.synapses {
            if syn.active && syn.source < num_neurons && syn.target < num_neurons {
                adj[syn.source].push((syn.target as u32, syn.weight));
            }
        }

        let mut row_ptr = Vec::with_capacity(num_neurons + 1);
        let mut col_idx = Vec::new();
        let mut base_weights = Vec::new();
        let mut row_scale = Vec::with_capacity(num_neurons);

        let mut offset: u32 = 0;
        for u in 0..num_neurons {
            row_ptr.push(offset);
            let edges = &mut adj[u];
            edges.sort_by_key(|&(v, _)| v);

            let max_abs = edges
                .iter()
                .map(|&(_, w)| w.abs())
                .fold(0.0f32, f32::max);
            let scale = if max_abs > 1e-6 { max_abs / 127.0 } else { 1.0 / 127.0 };
            row_scale.push(scale);

            for &(v, w) in edges.iter() {
                col_idx.push(v);
                let q = (w / scale).round().clamp(-127.0, 127.0) as i8;
                base_weights.push(q);
                offset += 1;
            }
        }
        row_ptr.push(offset);

        let num_edges = col_idx.len();
        let fatigue = graph.nodes.iter().map(|n| n.fatigue).collect();

        Self {
            num_neurons,
            row_ptr,
            col_idx,
            base_weights,
            row_scale,
            overlay_delta: vec![0i16; num_edges],
            extra_edges: HashMap::new(),
            fatigue,
        }
    }

    #[inline]
    pub fn effective_weight(&self, pre: usize, edge_idx: usize) -> f32 {
        let base_w = self.base_weights[edge_idx] as f32 * self.row_scale[pre];
        let overlay_w = self.overlay_delta[edge_idx] as f32 * OVERLAY_QUANT_SCALE;
        let fat = self.fatigue[pre].clamp(0.0, 0.95);
        (base_w + overlay_w) * (1.0 - fat)
    }

    /// Горячий цикл распространения спайков по активному набору нейронов без heap-аллокаций.
    #[inline]
    pub fn propagate_active(&self, active_set: &[u32], potentials: &mut [f32]) {
        for &u_u32 in active_set {
            let u = u_u32 as usize;
            if u >= self.num_neurons {
                continue;
            }
            let start = self.row_ptr[u] as usize;
            let end = self.row_ptr[u + 1] as usize;
            let scale = self.row_scale[u];
            let fat_factor = 1.0 - self.fatigue[u].clamp(0.0, 0.95);

            for e in start..end {
                let v = self.col_idx[e] as usize;
                let base_w = self.base_weights[e] as f32 * scale;
                let overlay_w = self.overlay_delta[e] as f32 * OVERLAY_QUANT_SCALE;
                potentials[v] += (base_w + overlay_w) * fat_factor;
            }

            if let Some(extras) = self.extra_edges.get(&u_u32) {
                for &(v_u32, delta_q) in extras {
                    let v = v_u32 as usize;
                    if v < potentials.len() {
                        let w = (delta_q as f32 * OVERLAY_QUANT_SCALE) * fat_factor;
                        potentials[v] += w;
                    }
                }
            }
        }
    }

    /// Пересборка base_weights / row_scale из overlay_delta и extra_edges при Sleep-консолидации.
    pub fn consolidate_sleep(&mut self) {
        let mut new_row_ptr = Vec::with_capacity(self.num_neurons + 1);
        let mut new_col_idx = Vec::new();
        let mut new_base_weights = Vec::new();
        let mut new_row_scale = Vec::with_capacity(self.num_neurons);

        let mut offset: u32 = 0;
        for u in 0..self.num_neurons {
            new_row_ptr.push(offset);
            let start = self.row_ptr[u] as usize;
            let end = self.row_ptr[u + 1] as usize;
            let old_scale = self.row_scale[u];

            let mut merged: Vec<(u32, f32)> = Vec::with_capacity(end - start);
            for e in start..end {
                let w = self.base_weights[e] as f32 * old_scale
                    + self.overlay_delta[e] as f32 * OVERLAY_QUANT_SCALE;
                if w.abs() > 1e-4 {
                    merged.push((self.col_idx[e], w));
                }
            }
            if let Some(extras) = self.extra_edges.get(&(u as u32)) {
                for &(v, dq) in extras {
                    let w = dq as f32 * OVERLAY_QUANT_SCALE;
                    if w.abs() > 1e-4 {
                        merged.push((v, w));
                    }
                }
            }
            merged.sort_by_key(|&(v, _)| v);

            let max_abs = merged.iter().map(|&(_, w)| w.abs()).fold(0.0f32, f32::max);
            let scale = if max_abs > 1e-6 { max_abs / 127.0 } else { 1.0 / 127.0 };
            new_row_scale.push(scale);

            for (v, w) in merged {
                new_col_idx.push(v);
                new_base_weights.push((w / scale).round().clamp(-127.0, 127.0) as i8);
                offset += 1;
            }
        }
        new_row_ptr.push(offset);

        let new_edges = new_col_idx.len();
        self.row_ptr = new_row_ptr;
        self.col_idx = new_col_idx;
        self.base_weights = new_base_weights;
        self.row_scale = new_row_scale;
        self.overlay_delta = vec![0i16; new_edges];
        self.extra_edges.clear();
        self.fatigue.fill(0.0);
    }

    pub fn save_ebg(&self, path: &str) -> std::io::Result<()> {
        let mut payload = Vec::new();
        for &v in &self.row_ptr {
            payload.extend_from_slice(&v.to_le_bytes());
        }
        for &v in &self.col_idx {
            payload.extend_from_slice(&v.to_le_bytes());
        }
        for &w in &self.base_weights {
            payload.push(w as u8);
        }
        for &s in &self.row_scale {
            payload.extend_from_slice(&s.to_le_bytes());
        }
        for &d in &self.overlay_delta {
            payload.extend_from_slice(&d.to_le_bytes());
        }

        let crc = simple_crc32(&payload);
        let mut file = File::create(path)?;
        let mut header_buf = [0u8; 64];
        header_buf[0..4].copy_from_slice(&EBG_MAGIC);
        header_buf[4..8].copy_from_slice(&EBG_VERSION.to_le_bytes());
        header_buf[8..12].copy_from_slice(&(self.num_neurons as u32).to_le_bytes());
        header_buf[12..16].copy_from_slice(&(self.col_idx.len() as u32).to_le_bytes());
        header_buf[16..20].copy_from_slice(&crc.to_le_bytes());

        file.write_all(&header_buf)?;
        file.write_all(&payload)?;
        Ok(())
    }

    pub fn load_ebg(path: &str) -> std::io::Result<Self> {
        let mut file = File::open(path)?;
        let mut header_buf = [0u8; 64];
        file.read_exact(&mut header_buf)?;

        if header_buf[0..4] != EBG_MAGIC {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                "Invalid EBG2 magic",
            ));
        }
        let version = u32::from_le_bytes(header_buf[4..8].try_into().unwrap());
        if version != EBG_VERSION {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                "Unsupported EBG version",
            ));
        }
        let num_neurons = u32::from_le_bytes(header_buf[8..12].try_into().unwrap()) as usize;
        let num_edges = u32::from_le_bytes(header_buf[12..16].try_into().unwrap()) as usize;
        let expected_crc = u32::from_le_bytes(header_buf[16..20].try_into().unwrap());

        let mut payload = Vec::new();
        file.read_to_end(&mut payload)?;
        if simple_crc32(&payload) != expected_crc {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                "EBG2 CRC32 mismatch",
            ));
        }

        let mut pos = 0;
        let mut row_ptr = Vec::with_capacity(num_neurons + 1);
        for _ in 0..=num_neurons {
            row_ptr.push(u32::from_le_bytes(payload[pos..pos + 4].try_into().unwrap()));
            pos += 4;
        }
        let mut col_idx = Vec::with_capacity(num_edges);
        for _ in 0..num_edges {
            col_idx.push(u32::from_le_bytes(payload[pos..pos + 4].try_into().unwrap()));
            pos += 4;
        }
        let mut base_weights = Vec::with_capacity(num_edges);
        for _ in 0..num_edges {
            base_weights.push(payload[pos] as i8);
            pos += 1;
        }
        let mut row_scale = Vec::with_capacity(num_neurons);
        for _ in 0..num_neurons {
            row_scale.push(f32::from_le_bytes(payload[pos..pos + 4].try_into().unwrap()));
            pos += 4;
        }
        let mut overlay_delta = Vec::with_capacity(num_edges);
        for _ in 0..num_edges {
            overlay_delta.push(i16::from_le_bytes(payload[pos..pos + 2].try_into().unwrap()));
            pos += 2;
        }

        Ok(Self {
            num_neurons,
            row_ptr,
            col_idx,
            base_weights,
            row_scale,
            overlay_delta,
            extra_edges: HashMap::new(),
            fatigue: vec![0.0; num_neurons],
        })
    }
}

fn simple_crc32(data: &[u8]) -> u32 {
    let mut crc: u32 = 0xFFFF_FFFF;
    for &b in data {
        crc ^= b as u32;
        for _ in 0..8 {
            let mask = (crc & 1).wrapping_neg();
            crc = (crc >> 1) ^ (0xEDB8_8320 & mask);
        }
    }
    !crc
}
