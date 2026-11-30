// SPDX-License-Identifier: AGPL-3.0-only
// SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
use hfmodem_engine::boundary::{Digest, WaveformId};
use sha2::{Digest as _, Sha256};

pub fn sha256(bytes: &[u8]) -> Digest {
    Digest(Sha256::digest(bytes).into())
}

pub fn waveform_id(pcm: &[f32]) -> WaveformId {
    let mut h = Sha256::new();
    for x in pcm {
        h.update(x.to_le_bytes());
    }
    WaveformId(Digest(h.finalize().into()))
}

pub fn to_hex(d: &Digest) -> String {
    d.0.iter().map(|b| format!("{b:02x}")).collect()
}

/// Lowercase only, so every digest has one spelling.
pub fn from_hex(s: &str) -> Option<Digest> {
    let b = s.as_bytes();
    if b.len() != 64 {
        return None;
    }
    let nibble = |c: u8| match c {
        b'0'..=b'9' => Some(c - b'0'),
        b'a'..=b'f' => Some(c - b'a' + 10),
        _ => None,
    };
    let mut out = [0u8; 32];
    for (i, pair) in b.chunks_exact(2).enumerate() {
        out[i] = nibble(pair[0])? << 4 | nibble(pair[1])?;
    }
    Some(Digest(out))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hex_round_trips_and_has_one_spelling() {
        let d = sha256(b"abc");
        assert_eq!(
            to_hex(&d),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );
        assert_eq!(from_hex(&to_hex(&d)), Some(d));
        assert_eq!(from_hex(&to_hex(&d).to_uppercase()), None);
        assert_eq!(from_hex("ab"), None);
    }

    #[test]
    fn little_endian_f32_wire_encoding() {
        // Exactly representable inputs keep the waveform hash contract exact.
        let pcm = [0.5f32, -1.0];
        let bytes: Vec<_> = pcm.into_iter().flat_map(f32::to_le_bytes).collect();
        assert_eq!(bytes, [0, 0, 0, 63, 0, 0, 128, 191]);
        assert_eq!(waveform_id(&pcm).0, sha256(&bytes));
    }
}
