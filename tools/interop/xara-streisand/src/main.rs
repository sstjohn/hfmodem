// SPDX-License-Identifier: AGPL-3.0-only
// SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
include!(concat!(env!("OUT_DIR"), "/station_path.rs"));

use std::io::{self, BufRead, Read, Write};
use station::{Modem, Options, Report};
use xara_arq::host::HostEvent;
use xara_phy::hf::level::Bandwidth;
use xara_testkit::hex;

fn main() {
    let args: Vec<String> = std::env::args().collect();
    assert_eq!(args.len(), 7);
    assert_eq!(args[1], "station");
    assert!(["500", "2300", "2750"].contains(&args[2].as_str()));
    // This adapter always selects the legacy HF profile, independent of date.
    assert!(!xara_phy::hf::uses_2027_tables());
    serve(args[2].parse().unwrap(), &args[3], &args[4], args[5] == "true", &args[6]);
}

// Requests are lines plus f64le PCM for STEP; replies are u32le-length events
// followed by equal-length PCM. Progress comes only from input samples.
fn serve(bw: Bandwidth, call: &str, remote: &str, registered: bool, comp: &str) {
    let mut cfg = xara_arq::hf::session::Config::new(bw, call);
    cfg.host.registered = registered;
    cfg.host.compression = match comp {
        "OFF" => xara_arq::compression::Compression::Off,
        "TEXT" => xara_arq::compression::Compression::Text,
        "FILES" => xara_arq::compression::Compression::Files,
        _ => panic!("bad compression"),
    };
    let mut s = station::hf::Station::new(cfg, Options::default());
    let mut input = io::stdin().lock();
    let mut out = io::stdout().lock();
    loop {
        let mut line = String::new();
        if input.read_line(&mut line).unwrap() == 0 { break; }
        let mut p = line.split_whitespace();
        let mut pcm = Vec::new();
        match p.next().unwrap() {
            "STEP" => {
                let n: usize = p.next().unwrap().parse().unwrap();
                assert!(n > 0 && n <= 4800);
                let mut b = vec![0; n * 8];
                input.read_exact(&mut b).unwrap();
                let x: Vec<f64> = b.chunks_exact(8).map(|v| f64::from_le_bytes(v.try_into().unwrap())).collect();
                let mut y = vec![0.0; n];
                s.process(&x, &mut y);
                pcm = y.iter().flat_map(|v| v.to_le_bytes()).collect();
            }
            "CONNECT" => { assert!(s.connect(call, remote, &[])); }
            "SEND" => { s.send(&hex::decode(p.next().unwrap()).unwrap()); }
            "DISCONNECT" => s.disconnect(),
            _ => panic!("bad command"),
        }
        let mut events = format!("STATE:{:?}\n", s.state());
        while let Some(e) = s.pop() {
            events += &match e {
                Report::Host(HostEvent::Data(d)) => format!("DATA:{}\n", hex::encode(&d)),
                other => format!("{other:?}\n"),
            };
        }
        out.write_all(&(events.len() as u32).to_le_bytes()).unwrap();
        out.write_all(events.as_bytes()).unwrap();
        out.write_all(&pcm).unwrap();
        out.flush().unwrap();
    }
}
